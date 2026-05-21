"""
DataForge v4 — AI Dataset Platform
4 separate pipelines: TEXT, IMAGE, AUDIO, VIDEO
Run: python app.py → http://localhost:5000
"""
import os, re, json, time, threading, hashlib, zipfile, uuid, warnings
import feedparser, requests, pandas as pd
from datetime import datetime
from collections import deque
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode, quote_plus, urljoin
from flask import Flask, render_template, request, jsonify, send_file

warnings.filterwarnings("ignore")

try:
    from ddgs import DDGS; DDGS_OK=True
except: DDGS_OK=False
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _sia=SentimentIntensityAnalyzer(); VADER_OK=True
except: VADER_OK=False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans; SK_OK=True
except: SK_OK=False
try:
    from bs4 import BeautifulSoup; BS4_OK=True
except: BS4_OK=False
try:
    from newspaper import Article as NA; NP_OK=True
except: NP_OK=False

app = Flask(__name__)
JOBS = {}
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept-Language":"en-US,en;q=0.9",
}

# File type definitions
IMAGE_EXTS = {".jpg",".jpeg",".png",".gif",".webp",".svg",".bmp",".tiff"}
AUDIO_EXTS = {".mp3",".wav",".ogg",".flac",".m4a",".aac",".wma",".opus"}
VIDEO_EXTS = {".mp4",".webm",".avi",".mov",".mkv",".flv",".wmv",".m4v"}

SKIP_DOMAINS = {"twitter.com","facebook.com","instagram.com","youtube.com","tiktok.com","linkedin.com"}

SIZE_PRESETS = {
    "small":     {"max_links":20,   "max_depth":5},
    "medium":    {"max_links":50,   "max_depth":20},
    "large":     {"max_links":100,  "max_depth":50},
    "xl":        {"max_links":200,  "max_depth":100},
    "unlimited": {"max_links":1000, "max_depth":200},
}

# ─── URL UTILS ───
def norm_url(url):
    try:
        p=urlparse(url)
        noise={"utm_source","utm_medium","utm_campaign","fbclid","gclid","ref"}
        qs={k:v for k,v in parse_qs(p.query).items() if k not in noise}
        return urlunparse((p.scheme,p.netloc,p.path,p.params,urlencode(qs,doseq=True),"")).rstrip("/")
    except: return url

def valid_url(url):
    if not url or not url.startswith("http"): return False
    try:
        p=urlparse(url)
        return not any(d in p.netloc for d in SKIP_DOMAINS)
    except: return False

def file_ext(url):
    try: return os.path.splitext(urlparse(url).path)[1].lower()
    except: return ""

def norm_topic(t):
    t=t.strip()
    t=re.sub(r"^(tell me about|what is|what are|explain|give me|search for|find|show me)\s+","",t,flags=re.I)
    return re.sub(r"[?.!]+$","",t).strip()

def decode_gnews(url):
    if "news.google.com/rss/articles/" not in url: return url
    try:
        import base64
        enc=url.split("/articles/")[-1].split("?")[0]+"=="
        dec=base64.urlsafe_b64decode(enc)
        s=dec.find(b"http")
        if s==-1: return url
        b=dec[s:]
        e=next((i for i,x in enumerate(b) if x<32 or x>126),len(b))
        return b[:e].decode("utf-8",errors="ignore")
    except: return url

# ─── LINK DISCOVERY ───
def discover(topic, max_links=50, log=None):
    clean=norm_topic(topic)
    if log: log(f"🧠 AI query: \"{clean}\"")
    seen,urls=[],[]

    def add(lst, name):
        n=0
        for u in lst:
            if u not in seen:
                seen.append(u); urls.append(u); n+=1
        if log: log(f"  ✓ {name}: +{n} ({len(urls)} total)")

    # DuckDuckGo
    if DDGS_OK:
        try:
            with DDGS() as d:
                add([norm_url(r.get("href","")or r.get("url","")) for r in d.text(f"{clean} site articles",max_results=min(max_links,150),safesearch="off") if r.get("href") or r.get("url")],"DuckDuckGo")
        except: pass

    # Google News RSS
    try:
        feed=feedparser.parse(f"https://news.google.com/rss/search?q={quote_plus(clean)}&hl=en")
        add([norm_url(decode_gnews(e.get("link",""))) for e in feed.entries[:min(max_links,150)] if e.get("link")],"Google News")
    except: pass

    # GDELT
    try:
        r=requests.get(f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote_plus(clean)}&mode=artlist&maxrecords={min(max_links,200)}&format=json",timeout=12,headers=HEADERS)
        add([norm_url(a.get("url","")) for a in r.json().get("articles",[]) if a.get("url")],"GDELT")
    except: pass

    # Reddit
    try:
        r=requests.get(f"https://www.reddit.com/search.json?q={quote_plus(clean)}&limit=50",headers={"User-Agent":"DataForge/4.0"},timeout=10)
        add([norm_url(p["data"].get("url","")) for p in r.json()["data"]["children"] if not p["data"].get("is_self",True)],"Reddit")
    except: pass

    # Hacker News
    try:
        r=requests.get(f"https://hn.algolia.com/api/v1/search?query={quote_plus(clean)}&tags=story&hitsPerPage=50",timeout=10,headers=HEADERS)
        add([norm_url(h.get("url","")) for h in r.json().get("hits",[]) if h.get("url")],"HackerNews")
    except: pass

    final=[u for u in urls if valid_url(u)][:max_links]
    if log: log(f"✅ {len(final)} unique links found")
    return final, clean

# ─── DOWNLOAD ANY FILE ───
def download_file(url, dest_folder, allowed_exts, log=None):
    """Download a file if its extension is in allowed_exts. Returns filename or ''"""
    try:
        ext=file_ext(url)
        if ext not in allowed_exts: return ""
        r=requests.get(url,timeout=15,headers=HEADERS,stream=True)
        r.raise_for_status()
        ct=r.headers.get("content-type","")
        # Double-check content type for audio/video
        h=hashlib.md5(url.encode()).hexdigest()[:12]
        fname=f"file_{h}{ext}"
        fpath=os.path.join(dest_folder,fname)
        if not os.path.exists(fpath):
            with open(fpath,"wb") as f:
                for chunk in r.iter_content(65536):
                    f.write(chunk)
        return fname
    except: return ""

# ─── PAGE CRAWLER ───
def crawl_page(url, mode, dest_folder, allowed_exts, visited, base_domain, queue_urls, max_pages, pages_done):
    """Crawl one page. Extract text OR find media links. Returns dict of results."""
    result={"url":url,"title":"","text":"","media":[]}
    try:
        resp=requests.get(url,timeout=12,headers=HEADERS)
        ct=resp.headers.get("content-type","")
        # If this URL IS a media file, download it directly
        ext=file_ext(url)
        if ext in allowed_exts:
            fname=download_file(url,dest_folder,allowed_exts)
            if fname:
                result["media"].append({"url":url,"filename":fname,"ext":ext,"alt":""})
            return result
        if "text/html" not in ct: return result
        resp.raise_for_status()
    except: return result

    if not BS4_OK: return result
    soup=BeautifulSoup(resp.text,"lxml")

    # Title
    if soup.title: result["title"]=(soup.title.string or "").strip()

    # ── TEXT mode: extract text ──
    if mode=="text":
        for tag in soup(["script","style","nav","footer","header","aside","noscript"]):
            tag.decompose()
        paras=[p.get_text(" ").strip() for p in soup.find_all(["p","h1","h2","h3","article","li"])]
        result["text"]=" ".join(p for p in paras if len(p)>30)

    # ── IMAGE mode: find <img> tags ──
    elif mode=="image":
        for img in soup.find_all("img"):
            src=img.get("src") or img.get("data-src") or img.get("data-lazy-src") or ""
            if not src: continue
            img_url=urljoin(url,src)
            ext2=file_ext(img_url)
            if ext2 not in allowed_exts: continue
            alt=img.get("alt","").strip()
            fname=download_file(img_url,dest_folder,allowed_exts)
            if fname:
                result["media"].append({"url":img_url,"filename":fname,"ext":ext2,"alt":alt})

    # ── AUDIO / VIDEO mode: find <audio>, <video>, <source>, <a> tags ──
    elif mode in ("audio","video"):
        found_urls=set()
        # <audio src>, <video src>, <source src>
        for tag in soup.find_all(["audio","video","source"]):
            src=tag.get("src","")
            if src:
                found_urls.add(urljoin(url,src))
        # <a href> linking to media files
        for a in soup.find_all("a",href=True):
            href=a.get("href","")
            full=urljoin(url,href)
            if file_ext(full) in allowed_exts:
                found_urls.add(full)
        # Also check data-src attributes
        for tag in soup.find_all(attrs={"data-src":True}):
            src=tag["data-src"]
            if file_ext(src) in allowed_exts:
                found_urls.add(urljoin(url,src))

        for mu in found_urls:
            ext2=file_ext(mu)
            if ext2 not in allowed_exts: continue
            fname=download_file(mu,dest_folder,allowed_exts)
            if fname:
                result["media"].append({"url":mu,"filename":fname,"ext":ext2,"alt":""})

    # ── Follow internal links ──
    if pages_done[0] < max_pages:
        for a in soup.find_all("a",href=True):
            href=a.get("href","").strip()
            if not href or href.startswith("#") or href.startswith("mailto:"): continue
            full=norm_url(urljoin(url,href))
            if valid_url(full) and urlparse(full).netloc==base_domain and full not in visited:
                queue_urls.append(full)

    return result

# ─── NLP ───
def sentiment(text):
    if not VADER_OK: return "NEUTRAL",0.0,0.0,0.0,0.0
    s=_sia.polarity_scores(text); c=s["compound"]
    return ("POSITIVE" if c>=0.05 else "NEGATIVE" if c<=-0.05 else "NEUTRAL"),round(c,4),round(s["pos"],4),round(s["neg"],4),round(s["neu"],4)

def cluster(texts,k=5):
    if not SK_OK or len(texts)<max(2,k): return [0]*len(texts),{i:f"topic_{i}" for i in range(k)}
    try:
        v=TfidfVectorizer(max_features=5000,stop_words="english",ngram_range=(1,2))
        X=v.fit_transform(texts); k2=min(k,len(texts))
        km=KMeans(n_clusters=k2,random_state=42,n_init=10); lbs=km.fit_predict(X)
        terms=v.get_feature_names_out()
        names={i:"_".join(terms[j] for j in c.argsort()[-3:][::-1]) for i,c in enumerate(km.cluster_centers_)}
        return lbs.tolist(),names
    except: return [0]*len(texts),{}

# ─── PIPELINE ───
def run_pipeline(job_id, topic, mode, preset, num_clusters, delay, formats, text_formats):
    job=JOBS[job_id]
    logs=job["logs"]

    def log(msg):
        logs.append({"ts":datetime.now().strftime("%H:%M:%S"),"msg":msg})
        job["last_update"]=time.time()

    try:
        cfg=SIZE_PRESETS.get(preset,SIZE_PRESETS["medium"])
        max_links=cfg["max_links"]; max_depth=cfg["max_depth"]

        job["status"]="running"
        log(f"🚀 DataForge v4 — Mode: {mode.upper()}")
        log(f"📋 Topic: '{topic}' | Sites: {max_links} | Pages/site: {max_depth}")

        if mode=="image":
            allowed_exts=set(formats) if formats else IMAGE_EXTS
            log(f"🖼️ Image formats: {', '.join(allowed_exts)}")
        elif mode=="audio":
            allowed_exts=set(formats) if formats else AUDIO_EXTS
            log(f"🎵 Audio formats: {', '.join(allowed_exts)}")
        elif mode=="video":
            allowed_exts=set(formats) if formats else VIDEO_EXTS
            log(f"🎬 Video formats: {', '.join(allowed_exts)}")
        else:
            allowed_exts=set()

        # ── Output folder ──
        safe=re.sub(r"[^a-zA-Z0-9_]","_",norm_topic(topic))[:25]
        ts=datetime.now().strftime("%Y%m%d_%H%M%S")
        job_folder=os.path.join(OUTPUT_DIR,f"{mode}_{safe}_{ts}")
        os.makedirs(job_folder,exist_ok=True)

        # Media subfolder
        media_folder=None
        if mode!="text":
            fname_map={"image":"images","audio":"audio","video":"videos"}
            media_folder=os.path.join(job_folder,fname_map[mode])
            os.makedirs(media_folder,exist_ok=True)
            log(f"📁 Files will be saved to: {fname_map[mode]}/")

        # ── Discover links ──
        seeds,clean=discover(topic,max_links=max_links,log=log)
        job["total_links"]=len(seeds)
        if not seeds:
            log("❌ No links found."); job["status"]="error"; return

        # ── Crawl ──
        log(f"🕷️ Crawling {len(seeds)} sites (up to {max_depth} pages each)...")
        text_rows=[]; media_rows=[]; visited=set()
        total_pages=0; total_media=0; text_bytes=0
        pages_done=[0]  # mutable ref

        for si,seed in enumerate(seeds):
            domain=urlparse(seed).netloc
            log(f"🌐 [{si+1}/{len(seeds)}] {domain}")
            q=deque([seed])
            site_pages=0

            while q and site_pages<max_depth:
                url=q.popleft()
                if url in visited: continue
                visited.add(url)

                res=crawl_page(url,mode,media_folder or "",allowed_exts,visited,domain,q,max_depth,pages_done)
                site_pages+=1; total_pages+=1; pages_done[0]+=1

                if mode=="text" and len(res["text"])>100:
                    sl,ss,sp,sn,snu=sentiment(res["text"])
                    text_rows.append({
                        "id":len(text_rows)+1,
                        "topic":clean,
                        "url":url,
                        "domain":domain,
                        "title":res["title"],
                        "text":res["text"],
                        "word_count":len(res["text"].split()),
                        "scraped_at":datetime.now().isoformat(),
                        "sentiment_label":sl,
                        "sentiment_score":ss,
                        "sentiment_pos":sp,
                        "sentiment_neg":sn,
                        "sentiment_neu":snu,
                        "topic_cluster_id":0,
                        "topic_label":"",
                    })
                    text_bytes+=len(res["text"].encode())

                for m in res["media"]:
                    media_rows.append({
                        "id":len(media_rows)+1,
                        "topic":clean,
                        "page_url":url,
                        "domain":domain,
                        "file_url":m["url"],
                        "filename":m["filename"],
                        "format":m["ext"],
                        "alt_text":m.get("alt",""),
                        "downloaded_at":datetime.now().isoformat(),
                    })
                    total_media+=1

            log(f"  ✅ {site_pages} pages | {total_media} {mode} files so far")
            job["scraped"]=total_pages
            job["progress"]=round((si+1)/len(seeds)*85)
            time.sleep(delay)

        # ── Text: cluster + save ──
        output_files=[]
        stats_domains={}

        if mode=="text":
            if not text_rows:
                log("❌ No text scraped."); job["status"]="error"; return

            log(f"🧩 Clustering {len(text_rows)} pages into {num_clusters} topics...")
            txts=[r["text"] for r in text_rows]
            cids,cnames=cluster(txts,k=num_clusters)
            for i,r in enumerate(text_rows):
                r["topic_cluster_id"]=cids[i]
                r["topic_label"]=cnames.get(cids[i],f"topic_{cids[i]}")

            df=pd.DataFrame(text_rows)

            # Save CSV
            if "csv" in text_formats or not text_formats:
                csv_path=os.path.join(job_folder,"text_dataset.csv")
                df.to_csv(csv_path,index=False)
                sz=os.path.getsize(csv_path)/(1024*1024)
                log(f"💾 CSV saved: text_dataset.csv ({sz:.2f} MB)")
                output_files.append(csv_path)

            # Save JSON
            if "json" in text_formats or not text_formats:
                json_path=os.path.join(job_folder,"text_dataset.json")
                df.to_json(json_path,orient="records",indent=2,force_ascii=False)
                sz=os.path.getsize(json_path)/(1024*1024)
                log(f"💾 JSON saved: text_dataset.json ({sz:.2f} MB)")
                output_files.append(json_path)

            stats_domains=df["domain"].value_counts().head(5).to_dict()
            job["stats"]={
                "pages":len(text_rows),
                "words":int(df["word_count"].sum()),
                "size_mb":round(text_bytes/(1024*1024),2),
                "sentiment_pos":int((df["sentiment_label"]=="POSITIVE").sum()),
                "sentiment_neg":int((df["sentiment_label"]=="NEGATIVE").sum()),
                "sentiment_neu":int((df["sentiment_label"]=="NEUTRAL").sum()),
                "top_domains":stats_domains,
            }

        # ── Image/Audio/Video: save metadata CSV ──
        else:
            if not media_rows and total_media==0:
                log(f"⚠️ No {mode} files found. Try a different topic or site.")

            df=pd.DataFrame(media_rows) if media_rows else pd.DataFrame()
            meta_name={"image":"image_dataset","audio":"audio_dataset","video":"video_dataset"}[mode]

            if not df.empty:
                csv_path=os.path.join(job_folder,f"{meta_name}.csv")
                df.to_csv(csv_path,index=False)
                log(f"💾 Metadata CSV: {meta_name}.csv ({len(df)} files)")
                json_path=os.path.join(job_folder,f"{meta_name}.json")
                df.to_json(json_path,orient="records",indent=2,force_ascii=False)
                log(f"💾 Metadata JSON: {meta_name}.json")
                stats_domains=df["domain"].value_counts().head(5).to_dict()

            # Count actual downloaded files
            actual_files=[]
            if media_folder and os.path.exists(media_folder):
                actual_files=os.listdir(media_folder)
                log(f"✅ {len(actual_files)} actual {mode} files downloaded to {mode}s/ folder")

            zip_mb_placeholder=sum(
                os.path.getsize(os.path.join(media_folder,f))
                for f in actual_files
                if os.path.exists(os.path.join(media_folder,f))
            )/(1024*1024) if media_folder else 0

            job["stats"]={
                "pages":total_pages,
                "images":total_media if mode=="image" else 0,
                "audio_files":total_media if mode=="audio" else 0,
                "video_files":total_media if mode=="video" else 0,
                "size_mb":round(zip_mb_placeholder,2),
                "zip_mb":0,
                "top_domains":stats_domains,
            }

        job["progress"]=90
        log("📦 Creating ZIP archive...")

        # ── ZIP everything ──
        zip_name=f"{mode}_{safe}_{ts}.zip"
        zip_path=os.path.join(OUTPUT_DIR,zip_name)
        with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as zf:
            for root,dirs,files in os.walk(job_folder):
                for f in files:
                    fp=os.path.join(root,f)
                    zf.write(fp,os.path.relpath(fp,OUTPUT_DIR))

        zip_mb=os.path.getsize(zip_path)/(1024*1024)
        if job["stats"]: job["stats"]["zip_mb"]=round(zip_mb,2)

        job["status"]="done"
        job["filename"]=zip_name
        job["filepath"]=zip_path
        job["progress"]=100
        log(f"✅ Done! ZIP: {zip_name} ({zip_mb:.2f} MB)")
        log("🎉 Download your dataset below!")

    except Exception as e:
        import traceback
        log(f"❌ {str(e)}")
        log(traceback.format_exc()[:400])
        job["status"]="error"

# ─── ROUTES ───
@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/start",methods=["POST"])
def start():
    d=request.json
    topic=d.get("topic","").strip()
    if not topic: return jsonify({"error":"Topic required"}),400
    mode=d.get("mode","text")
    preset=d.get("size_preset","medium")
    clusters=int(d.get("num_clusters",5))
    delay=float(d.get("delay",0.3))
    formats=d.get("formats",[])
    text_formats=d.get("text_formats",["csv","json"])
    jid=str(uuid.uuid4())[:8]
    JOBS[jid]={"status":"starting","logs":[],"progress":0,"scraped":0,
               "total_links":0,"filename":None,"filepath":None,
               "stats":None,"last_update":time.time()}
    threading.Thread(target=run_pipeline,
        args=(jid,topic,mode,preset,clusters,delay,formats,text_formats),
        daemon=True).start()
    return jsonify({"job_id":jid})

@app.route("/api/status/<jid>")
def status(jid):
    j=JOBS.get(jid)
    if not j: return jsonify({"error":"Not found"}),404
    return jsonify({"status":j["status"],"progress":j["progress"],
                    "scraped":j["scraped"],"total_links":j["total_links"],
                    "logs":j["logs"][-80:],"filename":j["filename"],"stats":j["stats"]})

@app.route("/api/download/<jid>")
def download(jid):
    j=JOBS.get(jid)
    if not j or not j.get("filepath"): return jsonify({"error":"Not ready"}),404
    return send_file(j["filepath"],as_attachment=True,
                     download_name=j["filename"],mimetype="application/zip")

@app.route("/api/presets")
def presets(): return jsonify(SIZE_PRESETS)

if __name__=="__main__":
    print("="*50)
    print("  DataForge v4 — http://localhost:5000")
    print("="*50)
    app.run(debug=False,host="0.0.0.0",port=5000,threaded=True)

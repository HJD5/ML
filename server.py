"""Local HTTP API and frontend. Run with python serve.py."""
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv
import json
import secrets
import threading
import time
import asyncio
import zipfile
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from starlette.concurrency import run_in_threadpool
from model import fit, METHODS
from semantic import available

ROOT=Path(__file__).parent
@asynccontextmanager
async def lifespan(app):
    async def prune():
        while True:
            await asyncio.sleep(60)
            with LOCK:
                expired=[key for key,item in RUNS.items() if time.monotonic()-item['created']>7200]
                for key in expired:RUNS.pop(key,None)
    task=asyncio.create_task(prune())
    try:yield
    finally:
        task.cancel()
        try:await task
        except asyncio.CancelledError:pass
app=FastAPI(title='Ғылыми мақалаларды топтастыру',version='3.1',docs_url='/api/docs',lifespan=lifespan)
MAX_BYTES=12*1024*1024
LOCK=threading.RLock()
COMPUTE=threading.BoundedSemaphore(1)
RUNS=OrderedDict()
DATASETS={'real':'real_100_ru.csv','holdout':'final_100_ru.csv','demo':'demo_ru.csv'}

class TrainRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    dataset:str='real'
    csv_text:str|None=Field(None,max_length=MAX_BYTES)
    method:str='lemma_lsa'
    k:int|None=Field(None,ge=2,le=30)

class ArticleRequest(BaseModel):
    title:str=Field('',max_length=30000)
    abstract:str=Field('',max_length=30000)

def records(frame):
    return json.loads(frame.to_json(orient='records',force_ascii=False))

def parse_csv(text):
    if not text.strip():
        raise ValueError('CSV файлы бос.')
    # Inspect headers before pandas can silently rename duplicate ones.
    sample=text.lstrip('\ufeff')
    try:
        dialect=csv.Sniffer().sniff(sample[:8192],delimiters=',;\t')
    except csv.Error:
        raise ValueError('CSV бөлгішін анықтау мүмкін болмады. Үтір, нүктелі үтір немесе табуляция қолданыңыз.')
    headers=next(csv.reader(StringIO(sample),dialect))
    normalized=[value.strip() for value in headers]
    if len(set(normalized))!=len(normalized):
        raise ValueError('CSV бағандарының атаулары қайталанады.')
    frame=pd.read_csv(StringIO(sample),sep=dialect.delimiter,nrows=5001)
    frame.columns=normalized
    if len(frame)>5000:
        raise ValueError('Файлда тым көп жол бар. Ең көбі 2000 толық мақала жүктеңіз.')
    return frame

def load_frame(req):
    if req.csv_text is not None:
        return parse_csv(req.csv_text)
    if req.dataset not in DATASETS:
        raise ValueError('Деректер жиынтығы табылмады.')
    return pd.read_csv(ROOT/'data'/DATASETS[req.dataset])

def lookup(token):
    with LOCK:
        item=RUNS.get(token)
        if item is None or time.monotonic()-item['created']>7200:
            RUNS.pop(token,None)
            raise HTTPException(404,'Нәтиже сессиясы аяқталды. Мақалаларды қайта топтастырыңыз.')
        RUNS.move_to_end(token)
        return item

def validate_method(method):
    if method not in METHODS:
        raise ValueError('Модель түрі белгісіз.')
    if method=='semantic' and not available():
        raise ValueError('Семантикалық модель орнатылмаған. install_semantic.bat файлын іске қосыңыз.')

def execute(req):
    validate_method(req.method)
    if not COMPUTE.acquire(blocking=False):
        raise HTTPException(409,'Басқа есептеу орындалуда. Аяқталған соң қайталаңыз.')
    try:
        started=time.monotonic()
        frame=load_frame(req)
        model=fit(frame,req.k,req.method)
        token=secrets.token_urlsafe(24)
        with LOCK:
            RUNS[token]=dict(model=model,created=time.monotonic())
            # Bounded cache: article text lives only in process memory; user exports are explicit.
            while len(RUNS)>8:
                RUNS.popitem(last=False)
        return dict(run_id=token,metrics=model.metrics,groups=records(model.groups),articles=records(model.data),
                    points=records(model.points),scores=records(model.scores),elapsed_seconds=round(time.monotonic()-started,2))
    finally:
        COMPUTE.release()

@app.middleware('http')
async def local_requests(request:Request,call_next):
    length=request.headers.get('content-length','0')
    try:
        if int(length)>MAX_BYTES:
            return JSONResponse({'detail':'Файл көлемі 12 МБ-тан аспауы керек.'},status_code=413)
    except ValueError:
        return JSONResponse({'detail':'Сұрау көлемі қате.'},status_code=400)
    if request.method not in ('GET','HEAD','OPTIONS'):
        origin=request.headers.get('origin')
        if origin and origin!=str(request.base_url).rstrip('/'):
            return JSONResponse({'detail':'Сұрау осы қолданбадан жіберілуі керек.'},status_code=403)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='same-origin'
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control']='no-store'
    return response

@app.exception_handler(ValueError)
async def value_error(request,exc):
    return JSONResponse({'detail':str(exc)},status_code=422)

@app.get('/api/health')
def health():
    return dict(status='ok',version='3.1',semantic_available=available())

@app.get('/api/config')
def config():
    return dict(methods=[dict(id=key,name=value,available=key!='semantic' or available()) for key,value in METHODS.items()],
                datasets=[dict(id=key,name=value) for key,value in DATASETS.items()],
                languages=['kk','ru','en','tr'],version='3.1')

@app.get('/api/data/{name}')
def data(name:str):
    if name not in DATASETS:
        raise HTTPException(404,'Деректер табылмады.')
    return FileResponse(ROOT/'data'/DATASETS[name],media_type='text/csv',filename=DATASETS[name])

@app.post('/api/train')
async def train(req:TrainRequest):
    return await run_in_threadpool(execute,req)

@app.get('/api/runs/{token}')
def existing_run(token:str):
    model=lookup(token)['model']
    return dict(run_id=token,metrics=model.metrics,groups=records(model.groups),articles=records(model.data),
                points=records(model.points),scores=records(model.scores))

@app.post('/api/runs/{token}/predict')
async def predict(token:str,req:ArticleRequest):
    model=lookup(token)['model']
    def compute():
        result=model.inspect(req.title,req.abstract)
        result['neighbors']=records(result['neighbors'])
        return result
    return await run_in_threadpool(compute)

@app.post('/api/runs/{token}/compare')
async def compare(token:str):
    item=lookup(token)
    def compute():
        if not COMPUTE.acquire(blocking=False):
            raise HTTPException(409,'Есептеу орындалуда. Кейінірек қайталаңыз.')
        try:
            output=[]
            for method in METHODS:
                if method=='semantic' and not available():
                    continue
                result=fit(item['model'].data,item['model'].metrics['clusters'],method)
                output.append(result.metrics)
            return dict(results=output,mode='same_k_training_corpus',k=item['model'].metrics['clusters'])
        finally:
            COMPUTE.release()
    return await run_in_threadpool(compute)

def safe_csv(frame):
    # Excel formula injection protection at export only; original training text is preserved.
    safe=frame.copy()
    for col in safe.select_dtypes(include=['object','string']).columns:
        safe[col]=safe[col].map(lambda value: "'"+value if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')) else value)
    return safe.to_csv(index=False).encode('utf-8-sig')

@app.get('/api/runs/{token}/export')
def export(token:str):
    model=lookup(token)['model']
    buffer=BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,table in [('articles',model.data),('groups',model.groups),('k_selection',model.scores),('projection',model.points)]:
            archive.writestr(name+'.csv',safe_csv(table))
        archive.writestr('metrics.json',json.dumps(model.metrics,ensure_ascii=False,indent=2))
        archive.writestr('READ_ME.txt','Нәтиже жергілікті есептелді. ARI — пайыздық дәлдік емес. SVD картасы қашықтықты бұрмалайды. needs_review — эвристикалық белгі. CSV экспортында Excel формулалары апострофпен бейтараптандырылған.\n')
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="publication-results.zip"'})

@app.get('/api/benchmark')
def benchmark():
    path=ROOT/'benchmark'/'comparison_v3.csv'
    if not path.exists():
        path=ROOT/'benchmark'/'comparison.csv'
    return dict(results=records(pd.read_csv(path)))

app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='frontend')

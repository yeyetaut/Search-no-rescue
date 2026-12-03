"""Local-only annotation review. Originals are never modified or uploaded."""
import argparse
import hashlib
import json
import mimetypes
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from dataset import validate_box

ROOT=Path(__file__).resolve().parent
ANNOTATIONS=ROOT/'annotations.json'
SOURCE=ROOT.parent/'poster_dataset'
TOKEN=secrets.token_urlsafe(32)


class Handler(BaseHTTPRequestHandler):
    def reply(self,code,body,mime='application/json'):
        if not isinstance(body,bytes):
            body=json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            url=urlparse(self.path)
            raw=ANNOTATIONS.read_bytes()
            if url.path=='/':
                self.reply(200,(ROOT/'review.html').read_text().replace('__TOKEN__',TOKEN).encode(),'text/html; charset=utf-8')
            elif url.path=='/api':
                data=json.loads(raw)
                data['revision']=hashlib.sha256(raw).hexdigest()
                self.reply(200,data)
            elif url.path=='/image':
                i=int(parse_qs(url.query)['i'][0])
                records=json.loads(raw)['images']
                if not 0 <= i < len(records):
                    raise ValueError('Invalid image index')
                path=(SOURCE/records[i]['path']).resolve()
                if not path.is_relative_to(SOURCE.resolve()):
                    raise ValueError('Invalid image path')
                self.reply(200,path.read_bytes(),mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            else:
                self.reply(404,{'error':'Not found'})
        except Exception as e:
            self.reply(400,{'error':str(e)})

    def do_POST(self):
        if self.path!='/save' or self.headers.get('X-Review-Token')!=TOKEN:
            self.reply(403,{'error':'Invalid review request'})
            return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0 < length < 100000:
                raise ValueError('Invalid request size')
            body=json.loads(self.rfile.read(length))
            raw=ANNOTATIONS.read_bytes()
            if body.get('revision')!=hashlib.sha256(raw).hexdigest():
                self.reply(409,{'error':'Annotations changed in another window. Reload before editing.'})
                return
            data=json.loads(raw)
            i=body['index']
            if type(i) is not int or not 0 <= i < len(data['images']):
                raise ValueError('Invalid index')
            row=data['images'][i]
            if body['split'] not in ('train','val','test','exclude'):
                raise ValueError('Invalid split')
            if type(body['reviewed']) is not bool or not isinstance(body['boxes'],list):
                raise ValueError('Invalid review state')
            for box in body['boxes']:
                validate_box(box,row['width'],row['height'])
            row.update(boxes=body['boxes'],reviewed=body['reviewed'],split=body['split'])
            tmp=ANNOTATIONS.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,indent=2))
            tmp.replace(ANNOTATIONS)
            self.reply(200,{'revision':hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest()})
        except Exception as e:
            self.reply(400,{'error':str(e)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--annotations',type=Path,default=ANNOTATIONS)
    a=p.parse_args()
    SOURCE=a.source.resolve()
    ANNOTATIONS=a.annotations.resolve()
    if not ANNOTATIONS.exists():
        p.error('Run prepare.py first')
    print(f'Open http://127.0.0.1:{a.port} — Ctrl-C stops the local server.',flush=True)
    HTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

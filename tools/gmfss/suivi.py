# Serves the training dashboard to the local network (phone), and nothing else: the page and the train.log files.
#
#   python tools/gmfss/suivi.py [port]
import os, re, sys
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PAGE = '/test/gmfss-suivi.html'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            self.send_response(302)
            self.send_header('Location', PAGE)
            self.end_headers()
            return
        log = re.fullmatch(r'/tools/\.cache/gmfss-train/([\w-]+)/train\.log', path)
        if path == PAGE:
            file, kind = os.path.join(ROOT, 'test', 'gmfss-suivi.html'), 'text/html'
        elif log:
            file, kind = os.path.join(ROOT, 'tools', '.cache', 'gmfss-train', log[1], 'train.log'), 'text/plain'
        else:
            return self.send_error(404)
        try:
            with open(file, 'rb') as f:
                body = f.read()
        except OSError:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Last-Modified', formatdate(os.path.getmtime(file), usegmt=True))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8128
print(f'suivi : port {port}', flush=True)
ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()

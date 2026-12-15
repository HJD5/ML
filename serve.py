"""Launch the local application, avoiding Streamlit's module cache."""
import argparse
import socket
import threading
import webbrowser
import uvicorn

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1',args.port))
        except OSError:
            parser.error(f'Port {args.port} is busy. Close the old server or use --port 8502.')
    if not args.no_browser:
        threading.Timer(1.5,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}/')).start()
    uvicorn.run('server:app',host='127.0.0.1',port=args.port,log_level='info')

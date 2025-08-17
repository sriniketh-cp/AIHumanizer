import os
import subprocess
import time
import socket

# Absolute path to your application directory
app_dir = '/home/sxk5ejlxa4a3/streamlit_app/public'
start_script = os.path.join(app_dir, 'start_streamlit.sh')

# Check if Streamlit is already running
s = socket.socket()
try:
    s.connect(('127.0.0.1', 8501))
    s.close()
    streamlit_running = True
except:
    streamlit_running = False

# Start Streamlit if not running
if not streamlit_running:
    subprocess.Popen(["bash", start_script], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    time.sleep(5)

# WSGI application placeholder
def application(environ, start_response):
    status = '200 OK'
    output = b"Streamlit app running on port 8501"
    headers = [('Content-type', 'text/plain'), ('Content-Length', str(len(output)))]
    start_response(status, headers)
    return [output]

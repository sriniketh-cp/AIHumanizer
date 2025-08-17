#!/bin/bash
# Activate the Python virtual environment created by cPanel
source /home/sxk5ejlxa4a3/virtualenv/streamlit_app/public/3.x/bin/activate

# Go to the folder where app.py is located
# shellcheck disable=SC2164
cd /home/sxk5ejlxa4a3/streamlit_app/public

# Start Streamlit
nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 &

FROM python:3.13-slim
WORKDIR /app

# Install the CPU build of PyTorch first (much smaller than the CUDA build)
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY modell_A ./modell_A
COPY modell_B ./modell_B
COPY app.py agent.py erp.py ./

EXPOSE 7860
CMD ["python", "app.py"]

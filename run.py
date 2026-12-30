import logging
import socket
import sys

import uvicorn

from app.config import ServerConfig
from app.main import create_app

def port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1" if host == "0.0.0.0" else host, port)) == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = ServerConfig()
    if port_in_use(cfg.host, cfg.port):
        sys.exit(f"Port {cfg.port} sudah dipakai program lain. Ganti lewat variabel SHM_PORT.")
    if cfg.host not in ("127.0.0.1", "localhost"):
        logging.warning("Aplikasi belum punya login: siapa pun di jaringan bisa membuka kamera Anda")
    print(f"Buka http://localhost:{cfg.port} setelah model selesai dimuat. Ctrl+C untuk berhenti.", flush=True)
    uvicorn.run(create_app(cfg=cfg), host=cfg.host, port=cfg.port, log_level="warning", timeout_graceful_shutdown=5)

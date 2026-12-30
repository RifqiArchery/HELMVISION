import { bus, STATUS } from "./common.js";

/** Panel video satu kamera. Server menunggu balasan "ok" sebelum mengirim frame berikutnya, jadi tidak ada antrean. */
export class VideoPanel {
  constructor(parent) {
    this.root = Object.assign(document.createElement("div"), { className: "video" });
    this.canvas = document.createElement("canvas");
    this.cover = Object.assign(document.createElement("div"), { className: "cover", textContent: "Memuat" });
    this.root.append(this.canvas, this.cover);
    parent.append(this.root);
    this.onVisibility = () => (document.hidden ? this.close() : this.open());
    document.addEventListener("visibilitychange", this.onVisibility);
    this.onDown = () => this.showCover("Server terputus");
    bus.addEventListener("disconnected", this.onDown);
  }

  watch(id) {
    if (this.id === id) return;
    this.id = id;
    this.canvas.width = this.canvas.width;
    this.close();
    this.open();
  }

  open() {
    if (this.ws || this.id == null || document.hidden) return;
    const ws = this.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/video/${this.id}`);
    ws.binaryType = "blob";
    ws.onmessage = async ({ data }) => {
      try {
        const image = await createImageBitmap(data);
        if (this.ws === ws) {
          if (this.canvas.width !== image.width || this.canvas.height !== image.height) Object.assign(this.canvas, { width: image.width, height: image.height });
          this.canvas.getContext("2d").drawImage(image, 0, 0);
        }
        image.close();
      } finally {
        if (ws.readyState === WebSocket.OPEN) ws.send("ok");
      }
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      setTimeout(() => this.open(), 2000);
    };
  }

  close() {
    const ws = this.ws;
    this.ws = null;
    ws?.close();
  }

  showCover(text) {
    this.cover.hidden = !text;
    this.cover.textContent = text;
  }

  update(state) {
    this.showCover(state.status === "online" ? "" : [`Kamera ${STATUS[state.status].toLowerCase()}`, state.error].filter(Boolean).join(". "));
  }

  destroy() {
    this.id = null;
    this.close();
    document.removeEventListener("visibilitychange", this.onVisibility);
    bus.removeEventListener("disconnected", this.onDown);
    this.root.remove();
  }
}

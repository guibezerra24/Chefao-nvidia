"""Detecta EPI em imagem, vídeo, câmera V4L2 ou transmissão RTSP."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2


def run(args, stream=None):
    from ultralytics import YOLO

    model = YOLO(args.weights)

    def detect(frame):
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                               device=args.device, verbose=False)[0]
        detect.index += 1
        if stream is not None:
            ok, jpeg = cv2.imencode(".jpg", result.plot(), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("Falha ao codificar quadro")
            stream.write(jpeg.tobytes())
            stream.flush()
            return True
        boxes = result.boxes.cpu()
        objects = [{"classe": result.names[int(cls)], "confianca": round(float(conf), 4),
                    "xyxy": [round(float(v), 1) for v in xyxy]}
                   for cls, conf, xyxy in zip(boxes.cls, boxes.conf, boxes.xyxy)]
        print(json.dumps({"frame": detect.index - 1, "deteccoes": objects}), flush=True)
        if args.show:
            cv2.imshow("EPI", result.plot())
            return cv2.waitKey(1) & 0xff != ord("q")
        return True

    detect.index = 0
    if Path(args.source).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        frame = cv2.imread(args.source)
        if frame is None:
            sys.exit("Falha ao ler imagem")
        detect(frame)
        if args.show:
            cv2.waitKey(0)
        return
    local = args.source.isdigit() or args.source.startswith("/dev/")
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2 if local else cv2.CAP_ANY)
    try:
        if not cap.isOpened():
            sys.exit("Fonte indisponível. Verifique o dispositivo ou a URL da câmera.")
        while True:
            ok, frame = cap.read()
            if not ok:
                if detect.index and Path(args.source).is_file():
                    break
                sys.exit("A fonte deixou de entregar quadros")
            if not detect(frame) or (args.frames and detect.index >= args.frames):
                break
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="models/epi.pt")
    p.add_argument("--source", default="0")
    p.add_argument("--device", default="0", help="0 para GPU, cpu para CPU")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--conf", type=float, default=0.25)
    display = p.add_mutually_exclusive_group()
    display.add_argument("--show", action="store_true")
    display.add_argument("--mjpeg", action="store_true", help="Envia quadros JPEG anotados pela saída padrão")
    p.add_argument("--frames", type=int, default=0, help="0 processa até o fim")
    args = p.parse_args()
    if args.mjpeg:
        # Reservar o descritor original para vídeo e separar mensagens de bibliotecas.
        with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as stream:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            try:
                run(args, stream)
            except BrokenPipeError:
                pass
    else:
        run(args)

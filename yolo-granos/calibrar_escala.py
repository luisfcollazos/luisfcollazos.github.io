"""Calibra --escala auto para un detector: iguala la escala de predicción con la de entrenamiento.

Al recortar para entrenar (2_recortar_granos.py --escala auto), cada foto se reescala según la mediana de
sus cajas ETIQUETADAS. Al predecir no hay etiquetas y se usa la mediana de las cajas del DETECTOR. Si el
detector dibuja cajas algo más grandes que las etiquetas (por ejemplo un 8 %), todas las fotos se encogen
ese 8 % al predecir y los granos se ven más pequeños que al entrenar: los sanos pequeños pasan por malla.

Este script mide, en un split con etiquetas, cuánto más grandes (o pequeñas) son las cajas del detector y
guarda ese factor en preproceso.json de los recortes. 4_dos_etapas.py --escala auto lo aplica solo, si el
detector es el mismo. Vuelve a ejecutarlo cada vez que cambies de detector.

Uso:
  python calibrar_escala.py --det det.pt --data YoloDataset10/data.yaml --cls-data dataset_cls
"""

import argparse
import json
import statistics as st
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from comun import cargar_data_yaml, leer_etiquetas, listar_imagenes


def huella(ruta):
    """Identifica el archivo del detector aunque cambie de carpeta (Colab / PC): nombre de la carpeta del
    entrenamiento y tamaño en bytes."""
    p = Path(ruta)
    run = p.parent.parent.name if p.parent.name == "weights" else p.stem
    return {"run": run, "bytes": p.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cls-data", required=True, help="carpeta de recortes cuyo preproceso.json se actualiza")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz-det", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    f = Path(args.cls_data) / "preproceso.json"
    if not f.is_file():
        raise SystemExit(f"No existe {f}: genera antes los recortes con 2_recortar_granos.py --escala auto")
    pre = json.loads(f.read_text(encoding="utf-8"))
    if not pre.get("escala"):
        print("!! Los recortes no se hicieron con --escala auto: la calibración solo se usa con --escala auto")

    det = YOLO(args.det)
    data = cargar_data_yaml(args.data)
    ratios = []
    for p in listar_imagenes(data[args.split]):
        et = leer_etiquetas(p)
        if len(et) < 5:
            continue
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            r = det.predict(im, imgsz=args.imgsz_det, conf=args.conf, agnostic_nms=True, verbose=False)[0]
        if len(r.boxes) < 5:
            continue
        b = r.boxes.xyxy.cpu().numpy()
        lado_det = st.median(max(x2 - x1, y2 - y1) for x1, y1, x2, y2 in b)
        lado_et = st.median(max(w * W, h * H) for _, _, _, w, h in et)
        ratios.append(float(lado_det / lado_et))  # float de Python: numpy.float32 no se puede guardar en JSON
    if not ratios:
        raise SystemExit("Ninguna imagen con etiquetas y detecciones suficientes")
    ratios.sort()
    k = st.median(ratios)
    print(f"caja del detector / caja etiquetada en {len(ratios)} fotos: mediana {k:.3f}  "
          f"p10 {ratios[len(ratios) // 10]:.3f}  p90 {ratios[9 * len(ratios) // 10]:.3f}")
    if abs(k - 1) < 0.02:
        print("La diferencia es despreciable: la escala de predicción ya coincide con la de entrenamiento.")
    else:
        print(f"Al predecir, las fotos se {'encogían' if k > 1 else 'agrandaban'} un {abs(k - 1):.0%} respecto al "
              "entrenamiento. Con esta calibración --escala auto lo compensa.")
    pre["calibracion_detector"] = {**huella(args.det), "factor": round(k, 4), "split": args.split,
                                   "fotos": len(ratios)}
    f.write_text(json.dumps(pre), encoding="utf-8")
    print(f"Guardado en {f}")


if __name__ == "__main__":
    main()

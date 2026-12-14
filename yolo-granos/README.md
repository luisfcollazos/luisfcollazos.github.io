# Granos de café: diagnóstico y pipeline en dos etapas (YOLO)

Scripts para diagnosticar el modelo YOLO de 14 clases de defectos y probar la alternativa
**detector (1 clase) + clasificador (14 clases)**.

```bash
pip install -r requirements.txt   # ultralytics >= 8.3
```

## Entrenar en Google Colab

Abre `entrenar_colab.ipynb` en Colab (*Archivo → Abrir cuaderno → GitHub*, rama
`claude/yolo-grain-detection-kqf5bz`), activa la GPU y sube el dataset a Drive como
`MiDrive/granos/dataset_v2.zip`. El notebook:

- copia el dataset al disco local de Colab y corrige el `path` del `data.yaml`;
- entrena la línea base de una etapa y las dos etapas, guardando los pesos en Drive (`--project`);
- compara ambos enfoques en el split de test;
- si Colab se desconecta, retoma con `python 3_entrenar.py <etapa> --resume .../weights/last.pt`.
- lanza cada entrenamiento en segundo plano con su log en `MiDrive/granos/logs/` y muestra un resumen
  cada minuto. Así no se congela la salida de la celda, algo que en Colab parece un bloqueo del entrenamiento.

## Re-exportar desde Label Studio y empezar limpio

```bash
# 1. ver y luego borrar caches de Ultralytics (*.cache, *.npy) y salidas de estos scripts
python limpiar_caches.py --dataset ruta/dataset_viejo --salidas
python limpiar_caches.py --dataset ruta/dataset_viejo --salidas --borrar

# 2. export YOLO de Label Studio -> dataset nuevo con splits estratificados y data.yaml
python preparar_export.py --export ruta/export_labelstudio --out dataset_v2 --val 0.15 --test 0.15

# 3. verificar antes de entrenar
python 0_auditar_dataset.py   --data dataset_v2/data.yaml
python 0b_mosaico_clases.py   --data dataset_v2/data.yaml
```

Para unir clases (por ejemplo sanog y sanop en "sano") sin tocar Label Studio:

```bash
python preparar_export.py --export ruta/export_labelstudio --out dataset_v3 --fusionar sano=sanog,sanop
```

`preparar_export.py` toma los nombres del `classes.txt` del export (el mismo orden que los índices), reparte
las imágenes probando cientos de órdenes y elige el reparto más parejo por clase y por número de imágenes,
valida las etiquetas y nunca escribe sobre un dataset existente. Así no sobreviven `.txt` viejos de un export anterior.

Si re-exportas tras **corregir etiquetas**, conserva el reparto anterior con `--mismo-split`: cada imagen
vuelve al mismo train/val/test, así test sigue siendo el mismo conjunto y los resultados se pueden comparar
(las imágenes nuevas se reparten de forma estratificada):

```bash
python preparar_export.py --export ruta/export_nuevo --out dataset_v3 --fusionar sano=sanog,sanop --mismo-split dataset_v2
```

## Revisar el criterio de una clase

Para revisar TODOS los granos de una clase (no una muestra), a la misma escala y ordenados por tamaño,
marcando los que vienen de imágenes nuevas:

```bash
python revisar_clase.py --data YoloDataset6/data.yaml --clases Oreado,malla --anterior YoloDataset5
python marcar_errores.py --errores revision_clases/Oreado.csv --data YoloDataset6/data.yaml --out revision_clases/Oreado_imagenes
```

El segundo comando dibuja esos granos sobre las imágenes completas con su número del mosaico ("#12"),
para encontrarlos en Label Studio.

## Imperfecciones tolerables: umbrales por clase

Un grano "sano" puede tener imperfecciones leves. Con umbrales por clase, un grano solo se asigna a un
defecto si el clasificador está suficientemente seguro; si no, queda como sano. Se buscan en val con el
TAU ya elegido y se aplican en test una sola vez:

```bash
python 4_dos_etapas.py evaluar ... --split val  --ajuste-prior 0.5 --umbrales auto --out res_val
python 4_dos_etapas.py evaluar ... --split test --ajuste-prior 0.5 --umbrales res_val/umbrales.json
```

Por defecto cada umbral maximiza el F1 de su clase; con `--precision-min 0.8` se elige el menor umbral
que deja cada defecto con al menos 80 % de precisión (menos falsas alarmas, más defectos sin detectar).
El mismo `umbrales.json` sirve en `predecir` y en `preetiquetar_ls.py`.

## Fotos de celular (u otra cámara)

Primero mide en qué se diferencian de las del dataset (tamaño del grano en píxeles, nitidez, fondo, color):

```bash
python 0e_comparar_fotos.py --det det.pt --data YoloDataset8/data.yaml --fotos fotos_celular
```

Si el tamaño del grano cambia, `4_dos_etapas.py ... --escala auto` reescala cada foto para que el grano
mediano mida lo mismo que en el entrenamiento (el tamaño de referencia está en `preproceso.json` de los
recortes; regenéralos si tu `preproceso.json` no tiene `lado_mediano_px`). La nitidez y el color no se
pueden recuperar después: se mejoran con la forma de tomar la foto o entrenando con fotos de celular.

Para entrenar con fotos de celular mezcladas con las de cámara, genera los recortes con
`--escala auto` (cada foto se lleva al tamaño de grano del dataset, igual que al predecir) y
`--degradar 2` (copias desenfocadas/comprimidas de cada recorte de train). Al evaluar y predecir usa
también `--escala auto`; `4_dos_etapas.py` se detiene si no coincide con los recortes.

Después de entrenar el detector (y cada vez que regeneres los recortes), calibra la escala:
`python calibrar_escala.py --det det.pt --data data.yaml --cls-data dataset_cls`. Al entrenar, la escala
de cada foto sale de las cajas etiquetadas; al predecir, de las del detector. Si el detector dibuja cajas
algo más grandes, los granos se ven más pequeños que al entrenar (sanos pequeños -> malla). La
calibración guarda esa diferencia en `preproceso.json` y `--escala auto` la compensa.

## Control de calidad de cada foto

`4_dos_etapas.py predecir` califica cada foto antes de contar sus defectos: **OK**, **REVISAR** (resultado
menos fiable) o **REPETIR** (mejor tomarla de nuevo), según el brillo del fondo (foto subexpuesta), la
nitidez de los granos, su tamaño en la foto y cuántos se detectaron. El veredicto y el motivo aparecen en
la terminal, en `resumen_por_imagen.csv` y en la leyenda de cada imagen; la fila TOTAL deja fuera las
fotos a REPETIR. Los límites se ajustan con `--brillo-min/--brillo-ok`, `--nitidez-min/--nitidez-ok` y
`--min-granos`.

## Etiquetar imágenes nuevas con ayuda del modelo

1. Sube las imágenes nuevas al **mismo proyecto** de Label Studio (Import).
2. Pre-etiquétalas con el modelo de dos etapas (en tu PC, con Label Studio abierto; no hace falta GPU).
   El token está en Label Studio -> Account & Settings; el número de proyecto, en la dirección `.../projects/N/`:

   ```bash
   python preetiquetar_ls.py --url http://localhost:8080 --token TU_TOKEN --proyecto N \
       --det det_best.pt --cls cls_best.pt --ventana 128 --tamano "sano:ancho:UMBRAL:sanog:sanop"
   ```

   Solo toca las tareas sin etiquetar. Las propuestas entran como *predicciones*: no cuentan hasta que
   las corriges y pulsas **Submit**, y el export solo incluye tareas enviadas. `preetiquetas.csv` dice
   cuántos granos de cada clase propuso el modelo por imagen: empieza por las que tienen clases raras.
3. Exporta y prepara conservando el reparto anterior; las imágenes nuevas se reparten estratificadas:

   ```bash
   python preparar_export.py --export export_nuevo --out dataset_v6 --fusionar sano=sanog,sanop --mismo-split dataset_v5
   ```

   Las imágenes sin etiquetas se omiten (con aviso), para que una tarea a medio hacer no entre como
   imagen sin granos.

## 0. Antes de nada: revisa el umbral de la matriz de confusión

En Ultralytics 8.4+, la `confusion_matrix.png` que genera el entrenamiento se calcula con **conf = 0.001**,
el mismo umbral de validación que usa el mAP. Con ese umbral:

- la fila *background* (no detectados) queda casi en 0;
- la columna *background* (sobrantes) se llena de cajas de confianza muy baja;
- una caja de baja confianza con la clase equivocada puede quedar emparejada con el grano y contar como confusión.

Si la matriz original tiene ~1 no detectado y ~9.000 sobrantes, es muy probable que esto la esté distorsionando.
El paso 1 la recalcula con un umbral realista.

## Auditoría del dataset (hacer primero)

```bash
python 0_auditar_dataset.py --data data.yaml --grande sanog --pequeno sanop --dibujar 30
```

| Revisión | Qué reporta | Qué hacer |
|---|---|---|
| **Cajas solapadas** | duplicados (IoU ≥ 0.6) con la misma clase o con clases distintas, cajas que contienen a otra (abarcan varios granos) e IoU entre granos que se tocan | Corregir los duplicados (sobre todo los de distinta clase: el modelo recibe dos respuestas para el mismo grano). Revisar las muestras en `auditoria/muestras/`. |
| **Tamaño por clase** | ancho, largo y área del grano real (segmentado contra el fondo, sin depender de la orientación). Para sanog/sanop busca el mejor umbral único | Si el umbral acierta más de 95 %, fusionar las clases y **medir** el tamaño (ver abajo). Si acierta menos de 90 %, las etiquetas de tamaño no siguen una regla fija y conviene re-etiquetar. |
| **Clases raras** | instancias e imágenes por clase y split, con aviso si hay pocas en val/test | Ver la sección "Clases con pocas imágenes". |

Detalle en `auditoria/problemas_solapamiento.csv` y `auditoria/tamanos.csv`.

Para corregir en Label Studio las cajas que contienen a otra y los duplicados:

```bash
python revisar_contenidas.py --data dataset_v2/data.yaml --out auditoria/contenidas
```

Genera una imagen ampliada por caso (caja exterior o primera en azul, contenida o duplicada en rojo) y la posición de cada
caja en %, en las mismas unidades que muestra Label Studio.

También reporta las **cajas anormalmente pequeñas** por clase (`caja_pequena` en el CSV). Suelen indicar que
en algunas imágenes se etiquetó solo el defecto, por ejemplo el orificio de broca, y en otras el grano entero.

### Verificación visual de cada clase

```bash
python 0b_mosaico_clases.py --data data.yaml --modelo ruta/best.pt
```

- Imprime la tabla índice → nombre en el `data.yaml` → nombre guardado en el modelo → número de etiquetas.
  Marca los índices sin etiquetas y los nombres que no coinciden.
- Genera un mosaico por índice en `auditoria/mosaicos/`. Todos los recortes usan la misma ventana en píxeles,
  así que también se compara el tamaño. Si el mosaico de "vinagre" no muestra granos vinagre, los nombres
  están desalineados con los índices de las etiquetas.

### Cruce etiquetas vs. modelo

```bash
python 0c_cruce_modelo.py --model ruta/best.pt --data data.yaml --split val --imgsz 640
```

Para cada caja etiquetada, muestra qué clase predice el modelo entrenado. Aunque el modelo acierte poco, un
desajuste sistemático (por ejemplo, las cajas "sanop" predichas sobre todo como "vinagre") indica que las
etiquetas del dataset están corridas o renombradas respecto a las que se usaron para entrenar.

> Medir en píxeles solo es válido si la cámara está siempre a la misma distancia. La auditoría avisa si hay
> imágenes con resoluciones distintas.

## sanog/sanop: medir el tamaño en vez de aprenderlo

YOLO no conserva bien el tamaño absoluto: el aumento `scale` reescala las imágenes durante el entrenamiento
y el clasificador recibe cada recorte reescalado a 224 px. Si dos clases solo se diferencian por tamaño,
es más fiable que el modelo diga "sano" y que el tamaño se mida:

```bash
python 2_recortar_granos.py --data data.yaml --out dataset_cls --fusionar sano=sanog,sanop --balancear 300
python 3_entrenar.py clasificador --data dataset_cls
python 4_dos_etapas.py evaluar --det ... --cls ... --data data.yaml --tamano "sano:ancho:UMBRAL:sanog:sanop"
```

`UMBRAL` y la métrica (`ancho`, `largo` o `area`) salen de la auditoría. El ancho es lo más parecido a
cómo clasifica una malla o tamiz. Los granos que no se pueden aislar porque están pegados se miden con la caja,
de forma aproximada, y se informa cuántos fueron.

## malla, Oscuro y Oreado: usar lo que se sabe de cada clase

**malla = grano sano muy pequeño.** Es una regla de tamaño, igual que sanog/sanop. Primero mide si las
etiquetas la cumplen:

```bash
python 0_auditar_dataset.py --data YoloDataset7/data.yaml --grande sano --pequeno malla
```

Si algún umbral acierta más del 90-95 %, el tamaño se puede MEDIR en vez de aprender: el clasificador
aprende solo "sano" y cada sano por debajo del umbral pasa a malla.

```bash
python 2_recortar_granos.py ... --fusionar sano=sano,malla
python 4_dos_etapas.py evaluar ... --tamano "sano:ancho:UMBRAL:sano:malla"
```

**Oscuro y Oreado = grados de humedad**, que se ven como tono más o menos oscuro. Si la iluminación varía
entre fotos, el modelo confunde luz con humedad. `0d_iluminacion.py` mide el color del fondo y de los
granos sanos en cada foto; si es estable, baja el aumento de brillo del clasificador con
`3_entrenar.py clasificador --hsv-v 0.05`.

Si la iluminación varía (en este dataset el fondo varía ~11 % entre sesiones), corrígela en vez de
dejar que el modelo la tolere: `--normalizar-fondo` lleva el fondo de cada foto al mismo blanco antes de
recortar. Se usa igual en `2_recortar_granos.py`, `4_dos_etapas.py` y `preetiquetar_ls.py`; los recortes
guardan `preproceso.json` y `4_dos_etapas.py` se detiene si las opciones no coinciden.

## Clases con pocas imágenes (vinagre, broca)

- **En el pipeline de dos etapas el detector no se ve afectado**: para él todo es "grano". El desbalance
  solo pesa en el clasificador, donde `--balancear N` duplica recortes de las clases escasas (cada copia se
  aumenta distinto en cada época).
- Asegura que val y test tengan suficientes ejemplos de estas clases. Con 10–20 instancias, el recall de
  una clase cambia ±10 puntos por 2 granos.
- Lo que más ayuda es **capturar más imágenes de esas clases**. Por ejemplo, fotografiar bandejas solo con granos
  vinagre o broca separados de muestras ya clasificadas por un catador.
- Broca es un orificio pequeño: necesita resolución. Prueba el clasificador con `--imgsz 320`.

## Granos pegados

- Si los granos se tocan, la caja de uno incluye parte del vecino, y eso confunde tanto al detector como
  al recorte que ve el clasificador.
- La solución más efectiva está en la captura: separar los granos, por ejemplo con una bandeja con
  alvéolos o una vibración ligera.
- En el modelo, la alternativa es pasar a **segmentación** (`yolo11s-seg`). La máscara separa los granos
  aunque se toquen y permite medir el tamaño con exactitud. Requiere etiquetar con polígonos.

## 1. Diagnóstico del modelo actual

```bash
python 1_diagnostico_val.py --model ruta/best.pt --data data.yaml --imgsz 640
```

Compara cuatro configuraciones e imprime una tabla con P, R, mAP, aciertos, mal clasificados,
no detectados y sobrantes:

| fila | qué mide |
|---|---|
| `normal@0.001` | la matriz tal como la genera el entrenamiento |
| `normal` | la matriz con `--conf-matriz` (0.25 por defecto) |
| `agnostic_nms` | igual, pero con NMS sin tener en cuenta la clase (elimina cajas duplicadas de distinta clase sobre el mismo grano) |
| `single_cls` | solo localización: si el mAP50 es alto, el problema es clasificar y conviene el enfoque en dos etapas |

Las matrices quedan en `runs/detect/diag_*_matriz/`.

## 2. Dataset de clasificación (recortes de cada grano)

```bash
python 2_recortar_granos.py --data data.yaml --out dataset_cls --ventana 128 --balancear 600 --max-por-clase 3000 --yaml-detector data_1clase.yaml
```

- Recorta cada caja **etiquetada**. Con `--ventana 128` (recomendado) cada recorte es un cuadrado fijo de 128 px
  centrado en el grano, con la misma escala para todos, así el clasificador ve el tamaño real (sanog/sanop, malla).
  Sin `--ventana`, el recorte se ajusta a la caja con un 15 % de margen (`--margen`) y se pierde el tamaño.
  Usa el mismo `--ventana` en `4_dos_etapas.py`.
- `--balancear N` duplica recortes en *train* para las clases con menos de N ejemplos, y `--max-por-clase M`
  submuestrea la clase dominante a M recortes.
- `--yaml-detector` crea un `data.yaml` de una sola clase que reutiliza las mismas imágenes y etiquetas.
- Imprime cuántos recortes hay por clase y split, lo que sirve para ver el desbalance.

## 3. Entrenamiento

```bash
python 3_entrenar.py completo     --data data.yaml        --model yolo11s.pt     --imgsz 1280   # línea base 1 etapa
python 3_entrenar.py detector     --data data_1clase.yaml --model yolo11s.pt     --imgsz 1024
python 3_entrenar.py clasificador --data dataset_cls      --model yolo11s-cls.pt --imgsz 224
```

El clasificador desactiva **RandAugment**, que Ultralytics activa por defecto y que altera brillo, contraste y color
(además anula los HSV suaves). También limita el RandomResizedCrop (`scale=0.1`) para no borrar el tamaño.

Todos usan **aumentos de color suaves** (`hsv_h=0, hsv_s=0.1, hsv_v=0.15`) para no destruir el color
que distingue negro, oscuro, vinagre, oreado, cardenillo y blanqueado. También usan rotación libre y volteo
vertical, porque un grano no tiene orientación.

## 4. Evaluación y uso del pipeline

```bash
# matriz de confusión comparable a la de Ultralytics (mismo formato, IoU >= 0.5, conf >= 0.25)
# --iou ajusta el NMS (ver "Cajas que se tocan" en la auditoría); --tamano separa clases fusionadas
python 4_dos_etapas.py evaluar  --det runs/detect/det_granos/weights/best.pt \
                                --cls runs/classify/cls_granos/weights/best.pt --data data.yaml

# predicción sobre imágenes nuevas -> predicciones.csv (+ imágenes anotadas)
python 4_dos_etapas.py predecir --det ... --cls ... --source carpeta/ --guardar-imagenes
```

### Revisar errores para corregir etiquetas

```bash
python 4_dos_etapas.py evaluar --det ... --cls ... --data data.yaml --split train --ventana 128 \
    --cls-data dataset_cls --ajuste-prior 0.5 --guardar-errores errores_train
```

Guarda un recorte de cada grano mal clasificado en `errores_train/<etiqueta>__como__<predicho>/`, ordenados por
confianza del modelo (los primeros son los más probables de estar mal etiquetados), con un `_mosaico.jpg` por
carpeta y `errores.csv` con la imagen y la posición en % para Label Studio. Corrige con train y val, no con test.

Para ubicar esos granos en la imagen completa:

```bash
python marcar_errores.py --errores errores_train/errores.csv --data dataset_v2/data.yaml --out marcadas_train
```

Guarda una copia de cada imagen con los granos a revisar recuadrados y numerados ("3 sanog>vinagre"), en el mismo
orden que la hoja de revisión (de arriba hacia abajo, de izquierda a derecha), y un `indice.csv` con la zona de cada uno.

Para comparar de forma justa, contrasta la salida de `evaluar` con la fila `normal` del paso 1
(mismo umbral), no con la matriz original a conf 0.001.

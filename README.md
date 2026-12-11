<div align="center">

# Face Morphing

**Convierte una lista de fotos de rostros en un video de morphing fluido.**
Detección facial, malla editable, canvas a tu medida y exportación a MP4, todo en una app de escritorio.

`v2026.12` · by **NetTurner**

<!-- ============================================================
     ESPACIO PARA EL GIF
     1. Copia el archivo a docs/demo.gif (o cambia la ruta de abajo).
     2. Si el GIF pesa mucho para GitHub, usa la versión de 540x960.
     ============================================================ -->

<img src="docs/demo.gif" alt="Demo de Face Morphing" width="320">

</div>

---

## Descripción

**Face Morphing** detecta el rostro de cada foto, construye una malla facial con puntos semánticos (ojos, cejas, nariz, labios y contorno) y transforma un rostro en el siguiente con triángulos de Delaunay renderizados en GPU. Puedes corregir la malla a mano, elegir el tamaño del video antes de empezar y exportar el resultado a MP4.

## Características

- **Detección automática de rostros** con MediaPipe FaceMesh. Si no está disponible, usa OpenCV Haar como respaldo.
- **Malla de 61 puntos con orden fijo**: el ojo izquierdo de una foto siempre se empareja con el ojo izquierdo de la siguiente, sin cruces.
- **Editor de malla**: arrastra vértices, zoom con la rueda, mover vista, deshacer y restablecer la detección automática.
- **Ventana de canvas al iniciar**: tamaños horizontales, verticales y cuadrados, personalizado y adaptable, con fondo negro por defecto.
- **Fotos sin deformar**: se ajustan al alto del canvas. Si sobra ancho, se recortan manteniendo el rostro centrado; si falta, se rellena con el color de fondo.
- **Modo adaptable**: el canvas se calcula a partir de tus fotos (punto medio entre la más grande y la más pequeña).
- **Sin duplicados**: no permite agregar la misma imagen dos veces, aunque tenga otro nombre o esté en otra carpeta.
- **Render con GPU (ModernGL)** y respaldo en CPU si no hay OpenGL 3.3.
- **Controles de tiempo**: velocidad de transición, duración por rostro y línea de tiempo.
- **Exporta a MP4** al tamaño exacto del canvas, con barra de progreso y cancelación.
- **Arrastrar y soltar**, reordenar fotos arrastrando las tarjetas.
- **Tema oscuro y claro**, e interfaz en **English, Español y Português (Brasil)**.

## Requisitos

- Python **3.10** o superior
- Dependencias de `requirements.txt`:

| Paquete | Uso |
|---|---|
| PySide6 | Interfaz gráfica |
| opencv-python | Lectura de imágenes, escritura de video |
| numpy, scipy | Cálculo y triangulación de Delaunay |
| mediapipe | Detección de rostros y puntos faciales |
| moderngl | Render acelerado por GPU |

## Instalación

```bash
git clone https://github.com/<tu-usuario>/<tu-repositorio>.git
cd <tu-repositorio>

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

1. **Elige el canvas** en la ventana inicial: un tamaño predefinido, uno personalizado o *Adaptable*. Puedes cambiarlo después con el botón **Canvas...**
2. **Agrega fotos** arrastrándolas o con **Añadir imágenes** (mínimo 2 rostros). Si una foto tiene varios rostros, eliges cuál usar.
3. **Ajusta la malla** con el lápiz de cada tarjeta, si algún punto no quedó bien.
4. **Previsualiza** con Reproducir / Pausar y mueve la línea de tiempo.
5. **Exporta el video** con **Exportar vídeo**.

### Editor de malla

| Acción | Control |
|---|---|
| Mover un vértice | Arrastrar con clic izquierdo |
| Zoom | Rueda del ratón |
| Mover la vista | Clic derecho / central, o arrastrar el fondo |
| Restablecer vista | Doble clic en el fondo |

### Canvas

| Modo | Descripción |
|---|---|
| Horizontal | Full HD 16:9, HD 16:9, 3:2 (1080x720), 4:3, 1.91:1 |
| Vertical | 9:16 (Stories / Reels), 4:5, 3:4, 2:3 |
| Cuadrado | 1:1 (1080x1080 y 720x720) |
| Personalizado | Cualquier tamaño entre 64 y 4096 px (se ajusta a números pares) |
| Adaptable | Se calcula a partir de las fotos cargadas |

Los tamaños predefinidos se editan en `canvas_fit.py` (listas `PRESETS_*`).

## Estructura del proyecto

```
Face_Morphing_v2026.12/
├── main.py            # Ventana principal, importación, reproducción y exportación
├── canvas_dialog.py   # Ventana emergente para crear el canvas
├── canvas_fit.py      # Presets y ajuste de fotos al canvas (sin Qt)
├── image_io.py        # Carga segura de imágenes (sin Qt)
├── face_detector.py   # Detección de rostros y modelo de 61 puntos
├── gpu_morpher.py     # Morphing con Delaunay en GPU (ModernGL) o CPU
├── mesh_editor.py     # Editor interactivo de la malla
├── i18n_manager.py    # Traducciones desde archivos .ini
├── mui_icons.py       # Iconos SVG e icono de la aplicación
├── icon.png           # Icono de la app (512x512)
├── lang/              # locales_en.ini, locales_es.ini, locales_pt_br.ini
└── requirements.txt
```

## Seguridad y límites

La app procesa archivos de imagen que no controlas, así que aplica estos límites:

- Solo `.png`, `.jpg`, `.jpeg`, `.webp` y `.bmp`.
- Máximo **40 MB** por archivo y **80 megapíxeles** por imagen.
- Máximo **60 imágenes** por proyecto.
- Los nombres de archivo se muestran como texto plano (nunca como HTML).
- Las traducciones solo sustituyen marcadores `{nombre}`.

> Esta es una aplicación de escritorio. Si la usas dentro de un servicio web, hace falta una capa propia de subida de archivos, rutas de salida y límites por usuario. Los módulos `face_detector.py`, `gpu_morpher.py`, `canvas_fit.py` e `image_io.py` no dependen de Qt y se pueden reutilizar.

## Notas

- El video se exporta en MP4 con el códec `mp4v` a 30 fps. Para publicarlo en navegadores o redes puede ser necesario convertirlo a H.264 con ffmpeg.
- Para el icono en la barra de tareas de Windows, coloca `icon.png` junto a `main.py`.

## Licencia

Define aquí la licencia del proyecto (por ejemplo MIT) y agrega el archivo `LICENSE`.

## Créditos

Hecho por **NetTurner**.

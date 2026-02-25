import streamlit as st
from PIL import Image
import os
from ultralytics import YOLO
from utils import segment
from style_transfer.utils import apply_style_transfer
import math
from pathlib import Path


st.set_page_config(
    layout="wide",
    page_title="Style Transfer App",
    page_icon="🎨"
)

st.title("Segmentación + Style Transfer")
st.markdown("Aplicá estilos artísticos por objeto usando YOLOv8-seg.")

with st.sidebar:
    st.header("¿Qué hace esta app?")
    st.markdown("""
    Transformá tu imagen en una composición artística única.

    1️⃣ Detectamos automáticamente los objetos usando YOLOv8-seg  
    2️⃣ Podés elegir un estilo diferente para cada objeto  
    3️⃣ Combinamos todo en una nueva imagen creativa  

    La imágen resultante es la 'imágen bosterizada', 'imagen ricotera', etc.
    """)

# Cargar el modelo YOLOv8-seg
model = YOLO("yolov8n-seg.pt")

# Inicializar estado si no existe
if "segment_result" not in st.session_state:
    st.session_state.segment_result = None
    st.session_state.original_img = None
    st.session_state.mask_imgs = []
    st.session_state.cropped_list = []
    st.session_state.combined = None
    st.session_state.style_choices = []

# Mostrar clases del dataset COCO
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
]

with st.expander("📚 Ver clases del dataset COCO (80)"):
    num_cols = 4 
    cols = st.columns(num_cols)
    clases_por_col = math.ceil(len(COCO_CLASSES) / num_cols)
    
    for i in range(num_cols):
        with cols[i]:
            for j in range(i * clases_por_col, min((i + 1) * clases_por_col, len(COCO_CLASSES))):
                st.write(f"{j+1}. {COCO_CLASSES[j]}")

uploaded_file = st.file_uploader("Subí una imagen", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    original_img = Image.open(uploaded_file).convert("RGB")
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.image(original_img, caption="Imagen original", use_column_width=True)

    os.makedirs("images", exist_ok=True)
    image_path = os.path.join("images", uploaded_file.name)

    if st.button("Segmentar imagen", use_container_width=True):
        with st.spinner("Segmentando..."):
            result = segment(original_img, model, image_path)

        if result is not None:
            st.session_state.segment_result = result
            st.session_state.original_img = original_img

            cropped_list = []
            mask_imgs = []

            for mask_img in result["masks_imgs"]:
                mask_img = mask_img.resize(original_img.size)
                cropped = Image.composite(original_img, Image.new("RGB", original_img.size, (0, 0, 0)), mask_img)
                
                cropped_list.append(cropped)
                mask_imgs.append(mask_img)
            
            st.session_state.cropped_list = cropped_list
            st.session_state.mask_imgs = mask_imgs
            st.session_state.style_choices = [""] * len(cropped_list)

# Definimos los estilos que queremos mostrar visualmente
STYLE_PREVIEWS = {
    "Estilos casuales": ["boquita_juniors", "fuego", "noche_estrellada"],
    "Rock nacional": ["oktubre", "artaud", "bocanada"],
}

# Función para cargar imagen y hacerla cuadrada de tamaño fijo
def load_square_preview(image_path, size=100):
    """
    Carga una imagen y la convierte en un cuadrado de tamaño fijo
    """
    try:
        img = Image.open(image_path)
        
        # Hacer la imagen cuadrada (recortando el centro)
        width, height = img.size
        if width != height:
            # Calculamos el lado más chico para recortar un cuadrado del centro
            new_side = min(width, height)
            left = (width - new_side) // 2
            top = (height - new_side) // 2
            right = left + new_side
            bottom = top + new_side
            img = img.crop((left, top, right, bottom))
        
        # Redimensionar al tamaño deseado
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        return img
    except Exception as e:
        st.error(f"Error cargando {image_path}: {e}")
        return None

# Mostramos máscaras y permitimos selección de estilos por separado
if st.session_state.segment_result is not None:
    st.divider()
    
    # Título principal de la sección (el más grande)
    st.header("Elegí un estilo para cada máscara")
    st.divider()
    
    current_dir = Path(__file__).parent.absolute()
    preview_dir = current_dir / "style_transfer" / "preview"
    style_dir = current_dir / "style_transfer" / "transforms"
    
    # Mostramos las previews de estilos disponibles
    with st.container():
        # Subtítulo (segundo nivel)
        st.subheader("Estilos disponibles")
        
        # Verificamos que la carpeta de preview existe
        if not preview_dir.exists():
            st.error(f"❌ La carpeta de preview no existe: {preview_dir}")
        else:
            for categoria, estilos in STYLE_PREVIEWS.items():
                # Títulos de categoría (tercer nivel)
                st.markdown(f"##### {categoria}")  # Heading level 5 (bastante chico)
                
                # Creamos fila de imágenes para esta categoría
                cols = st.columns(len(estilos))
                for i, estilo in enumerate(estilos):
                    with cols[i]:
                        # Nombres de estilos (los más pequeños)
                        st.caption(f"**{estilo.replace('_', ' ').title()}**")  # caption es el texto más chico
                        
                        # Buscar la imagen
                        imagen_path = None
                        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                            posible = preview_dir / f"{estilo}{ext}"
                            if posible.exists():
                                imagen_path = posible
                                break
                        
                        if imagen_path and imagen_path.exists():
                            # Cargar y mostrar la imagen cuadrada de 100x100
                            preview_img = load_square_preview(imagen_path, size=100)
                            if preview_img:
                                st.image(preview_img, use_column_width=False, width=100)
                            else:
                                st.caption("❌ Error")
                        else:
                            st.caption("❌ No encontrada")
    
    st.divider()
    
    # Ahora sí, mostramos las máscaras con sus selectores
    style_files = [f for f in os.listdir(style_dir) if f.endswith(".pth")]
    
    if not style_files:
        st.warning("No se encontraron archivos .pth en la carpeta de estilos.")
    else:
        num_masks = len(st.session_state.cropped_list)
        for idx in range(num_masks):
            col_left, col_right = st.columns([1, 1])  # Dos columnas iguales
            
            with col_left:
                clase_idx = st.session_state.segment_result["clases"][idx]
                clase_nombre = COCO_CLASSES[clase_idx] if clase_idx < len(COCO_CLASSES) else f"Clase {clase_idx}"

                st.image(
                    st.session_state.cropped_list[idx],
                    caption=f"{clase_nombre}",
                    use_column_width=True,
                )
            
            with col_right:
                selected_style = st.selectbox(
                    "Elegí el estilo",
                    [""] + style_files,
                    key=f"style_select_{idx}",
                    format_func=lambda x: x.replace('.pth', '').replace('_', ' ').title() if x else "Sin estilo"
                )

                st.session_state.style_choices[idx] = selected_style
            
            st.divider()

        if st.button("Aplicar estilos seleccionados", use_container_width=True, type="primary"):
            combined = st.session_state.original_img.copy()

            for idx in range(len(st.session_state.cropped_list)):
                style_file = st.session_state.style_choices[idx]

                if style_file == "":
                    continue

                img = st.session_state.cropped_list[idx]
                mask_img = st.session_state.mask_imgs[idx]
                model_path = style_dir / style_file

                stylized = apply_style_transfer(img, model_path)
                stylized = stylized.resize(combined.size)

                combined = Image.composite(stylized, combined, mask_img)

            st.subheader("Resultado final")
            col1, col2 = st.columns(2)
            with col1:
                st.image(st.session_state.original_img, caption="Original", use_column_width=True)
            with col2:
                st.image(combined, caption="Estilizada", use_column_width=True)
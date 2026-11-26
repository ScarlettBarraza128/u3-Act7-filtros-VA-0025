# =====================================================
# EJEMPLO 4: MAGNITUD DEL GRADIENTE (SOBEL X + SOBEL Y)
# =====================================================
import os
import importlib
import cv2
import numpy as np
import matplotlib.pyplot as plt
print("Emily Barraza NC = 0025")
# Importar el módulo con guiones medios en su nombre
ff = importlib.import_module("funciones-frecuencia-0025")
obtener_espectro = ff.obtener_espectro
aplicar_filtro_frecuencia = ff.aplicar_filtro_frecuencia
normalizar_visualizacion = ff.normalizar_visualizacion
guardar_grafica = ff.guardar_grafica

# 1. Cargar directamente la imagen gato.JPG desde la carpeta raíz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta_gato = os.path.join(base_dir, "gato.JPG")
imagen = cv2.imread(ruta_gato, cv2.IMREAD_GRAYSCALE)

if imagen is None:
    raise FileNotFoundError(f"❌ No se encontró gato.JPG en: {ruta_gato}")

# 2. Definir kernels
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

# 3. Aplicar ambos filtros en frecuencia
resultado_x = aplicar_filtro_frecuencia(imagen, sobel_x)
resultado_y = aplicar_filtro_frecuencia(imagen, sobel_y)

# 4. Calcular la magnitud del gradiente: G = sqrt(Gx^2 + Gy^2)
# Nota: Usamos los resultados crudos (antes de normalizar) para la operación matemática correcta
magnitud_gradiente = np.sqrt(resultado_x**2 + resultado_y**2)

# 5. Normalizar todas las respuestas para visualización
img_x_norm = normalizar_visualizacion(resultado_x)
img_y_norm = normalizar_visualizacion(resultado_y)
img_mag_norm = normalizar_visualizacion(magnitud_gradiente)

# 6. Calcular espectros para visualización comparativa
espectro_x = obtener_espectro(resultado_x)
espectro_y = obtener_espectro(resultado_y)

# 7. Mostrar los 6 resultados en una cuadrícula de 2x3
figura, ejes = plt.subplots(2, 3, figsize=(18, 10))

# Fila 1: Imagen original y Espectros
ejes[0, 0].imshow(imagen, cmap="gray")
ejes[0, 0].set_title("1. Imagen Original - Gato")
ejes[0, 0].axis("off")

ejes[0, 1].imshow(espectro_x, cmap="gray")
ejes[0, 1].set_title("2. Espectro Sobel X")
ejes[0, 1].axis("off")

ejes[0, 2].imshow(espectro_y, cmap="gray")
ejes[0, 2].set_title("3. Espectro Sobel Y")
ejes[0, 2].axis("off")

# Fila 2: Respuestas espaciales y Magnitud
ejes[1, 0].imshow(img_x_norm, cmap="gray")
ejes[1, 0].set_title("4. Respuesta Sobel X (Verticales)")
ejes[1, 0].axis("off")

ejes[1, 1].imshow(img_y_norm, cmap="gray")
ejes[1, 1].set_title("5. Respuesta Sobel Y (Horizontales)")
ejes[1, 1].axis("off")

ejes[1, 2].imshow(img_mag_norm, cmap="gray")
ejes[1, 2].set_title("6. Magnitud del Gradiente (Todos los bordes)")
ejes[1, 2].axis("off")

plt.tight_layout()
guardar_grafica(figura, "04_comparacion_magnitud_gradiente_0025.png")
plt.show()
print("Emily Barraza NC = 0025")
# =====================================================
# EJEMPLO 1: IMAGEN ORIGINAL Y ESPECTRO DE FRECUENCIA
# =====================================================
import os
import importlib
import cv2
import matplotlib.pyplot as plt
print("Emily Barraza NC = 0025")
# Importar el módulo con guiones medios en su nombre
ff = importlib.import_module("funciones-frecuencia-0025")
obtener_espectro = ff.obtener_espectro
guardar_grafica = ff.guardar_grafica

# 1. Cargar directamente la imagen gato.JPG desde la carpeta raíz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta_gato = os.path.join(base_dir, "gato.JPG")
imagen = cv2.imread(ruta_gato, cv2.IMREAD_GRAYSCALE)

if imagen is None:
    raise FileNotFoundError(f"❌ No se encontró gato.JPG en: {ruta_gato}")

# 2. Calcular el espectro de frecuencia
espectro = obtener_espectro(imagen)

# 3. Mostrar dimensiones en consola
print("--- EJEMPLO 1 ---")
print("Imagen de gato.JPG cargada.")
print(f"Dimensiones: Alto={imagen.shape[0]}, Ancho={imagen.shape[1]}")

# 4. Crear la figura con 2 subgráficas (1 fila, 2 columnas)
figura, ejes = plt.subplots(1, 2, figsize=(12, 6))

# 5. Mostrar imagen original
ejes[0].imshow(imagen, cmap="gray")
ejes[0].set_title("Imagen Original - Gato (Dominio Espacial)")
ejes[0].axis("off")

# 6. Mostrar espectro de frecuencia
ejes[1].imshow(espectro, cmap="gray")
ejes[1].set_title("Espectro de Frecuencia (Dominio de Frecuencia)")
ejes[1].axis("off")

plt.tight_layout()

# 7. Guardar y mostrar
guardar_grafica(figura, "01_imagen_y_espectro_0025.png")
plt.show()
print("Emily Barraza NC = 0025")
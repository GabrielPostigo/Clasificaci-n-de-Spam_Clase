# Clasificación de spam

Este proyecto utiliza un cuaderno de Jupyter para explorar y clasificar mensajes como **spam** o **no spam** mediante técnicas de procesamiento del lenguaje natural y aprendizaje automático.

## Cuaderno

El análisis está en [`Ejercicio_de_clasificación_detección_de_spam.ipynb`](Ejercicio_de_clasificación_detección_de_spam.ipynb). Las celdas deben ejecutarse en orden, ya que las siguientes utilizan los datos y las variables creados anteriormente. El cuaderno:

1. Carga y explora los mensajes y sus categorías.
2. Limpia el texto en inglés con spaCy y NLTK: lematiza los términos y elimina palabras vacías y signos de puntuación.
3. Divide los datos en conjuntos de entrenamiento y prueba.
4. Convierte el texto en características mediante TF-IDF y ajusta un clasificador `LinearSVC` con búsqueda de hiperparámetros.
5. Compara otros clasificadores, entre ellos regresión logística, árboles de decisión, Random Forest, SVC y Naive Bayes.
6. Evalúa los resultados con precisión, exhaustividad, F1 y matrices de confusión.

## Datos

El cuaderno espera encontrar el conjunto de datos en `data/spam.csv`, con las columnas `Category` y `Message`. Las categorías originales son `spam` y `ham`; el cuaderno las transforma para entrenar los modelos. Mantén la estructura y los nombres de las columnas, o actualiza el código de carga si cambian.

## Instalación y ejecución

Desde la raíz del repositorio, instala las dependencias:

```bash
python -m pip install -r requirements.txt
```

Abre el cuaderno con un editor que admita Jupyter, como Visual Studio Code con su extensión de Jupyter, y ejecuta las celdas en orden. Es importante abrirlo desde la raíz del repositorio para que la ruta `data/spam.csv` se resuelva correctamente.

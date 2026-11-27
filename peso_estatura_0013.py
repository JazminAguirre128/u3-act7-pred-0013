# =====================================================
# EJEMPLO 1: Predicción de PRESIÓN ARTERIAL a partir de EDAD
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
# Meredith Aguirre NC = 0013

# 1️⃣ IMPORTAR LIBRERÍAS 0013
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 personas) 0013
# Edades en años (entre 20 y 80)
np.random.seed(42)  # Para que los resultados sean siempre iguales
edades = np.random.uniform(20, 80, 20)

# Presión arterial sistólica (mmHg) generada con una fórmula + ruido realista
# Fórmula base: presión ≈ 110 + 0.6*(edad - 20)
presiones = 110 + 0.6 * (edades - 20) + np.random.normal(0, 5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Edad_anios': edades,
    'Presion_arterial_mmHg': presiones
})

print("Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA" 0013
# X = entrada (edad), y = salida (presión arterial)
X = datos[['Edad_anios']]           # debe ser matriz (con doble corchete)
y = datos['Presion_arterial_mmHg']  # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO 0013
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES 0013
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO 0013
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Presión = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Edad")

# 7️⃣ PREDECIR UN CASO NUEVO 0013
nueva_edad = pd.DataFrame({'Edad_anios': [50]})  # persona de 50 años
presion_predicha = modelo.predict(nueva_edad)
print(f"\n👤 Para una persona de 50 años, la presión arterial predicha es: {presion_predicha[0]:.2f} mmHg")

# 8️⃣ VISUALIZAR RESULTADOS 0013
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Edad_anios'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Edad_anios'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = pd.DataFrame({'Edad_anios': np.linspace(20, 80, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(50, presion_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (50 años)')

plt.title(' Predicción de Presión Arterial a partir de la Edad', fontsize=14, fontweight='bold')
plt.xlabel('Edad (años)')
plt.ylabel('Presión Arterial Sistólica (mmHg)')
plt.legend()
plt.tight_layout()
plt.show()
print("Meredith Aguirre NC = 0013")
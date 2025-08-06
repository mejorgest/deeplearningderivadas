import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
#Paso a Paso
#Tamaño de los gráficos

figsize = (6,4)
dpi = 150
def f(x):
    return 2 * x * x * np.cos(x) - 5 * x


fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)

t1 = np.arange(-5.0, 5.0, 0.1)

ax.set_xlim(-5, 5)
ax.set_ylim(-45, 45)
ax.plot(t1, f(t1))

x = [-1.0]
y = [f(x[0])]
ax.plot(x,y,'ro')

print("X = ", x)
print("Y = ", y)

#La derivada de f (la pendiente).
# La derivada de f (la pendiente)
def df(x):
    return 4 * x * np.cos(x) - 2 * x * x * np.sin(x) - 5

pendiente = df(x[0])
print("Pendiente: ", pendiente)

eta = 0.05
x.append(x[0] - eta * pendiente)
y.append(f(x[0] - eta * pendiente))
print("X = ", x)
print("Y = ", y)


fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-5, 5)
ax.set_ylim(-45, 45)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')

x.append(x[1] - eta * df(x[1]))
y.append(f(x[1] - eta * df(x[1])))
print("X = ", x)
print("Y = ", y)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-5, 5)
ax.set_ylim(-45, 45)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


eta = 0.05
x = [-1.0]
y = [f(x[0])]
for i in range(20):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))
    
dt = pd.DataFrame({"X": x, "Y": y})
print(dt)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-5, 5)
ax.set_ylim(-45, 45)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


#¿Cómo encontrar un buen valor para la tasa de aprendizaje (eta)?
eta = 0.001
x = [-1.0]
y = [f(x[0])]
for i in range(2000):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))

    
fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-5, 5)
ax.set_ylim(-45, 45)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


#Animación


#Mínimos locales
%matplotlib inline

def f(x):
    return  x * np.cos(x)

t1 = np.arange(-10.0, 15.0, 0.1)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-10, 15)
ax.set_ylim(-10, 10)
ax.plot(t1, f(t1))
x = [-1.0]
y = [f(x[0])]
print("X = ", x)
print("Y = ", y)
ax.plot(x,y,'ro')


# La derivada de f (la pendiente)
def df(x):
    return np.cos(x) - x * np.sin(x)


eta = 0.05
x = [-9.0]
y = [f(x[0])]
for i in range(20):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))
    
dt = pd.DataFrame({"X": x, "Y": y})
print(dt)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-10, 15)
ax.set_ylim(-10, 10)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


eta = 0.05
x = [-4.0]
y = [f(x[0])]
for i in range(20):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))

dt = pd.DataFrame({"X": x, "Y": y})
print(dt)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-10, 15)
ax.set_ylim(-10, 10)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


eta = 0.05
x = [6.0]
y = [f(x[0])]
for i in range(20):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))
    
dt = pd.DataFrame({"X": x, "Y": y})
print(dt)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-10, 15)
ax.set_ylim(-10, 10)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


eta = 0.05
x = [7.0]
y = [f(x[0])]
for i in range(20):
    x.append(x[i] - eta * df(x[i]))
    y.append(f(x[i] - eta * df(x[i])))
    
dt = pd.DataFrame({"X": x, "Y": y})
print(dt)

fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.set_xlim(-10, 15)
ax.set_ylim(-10, 10)
ax.plot(t1, f(t1))
ax.plot(x,y,'ro')


#Ejemplo en 3D
def f(x,y):
    return x*x + 3*y

print("f(-10,10) = ", f(-10,10),"\n")

x = -10
y = 10
x0 = np.array([x,y])
print("x, y : ",x0)
fx0 = f(x0[0],x0[1])
print("fx0:",fx0)


def gradiente_f(x,y):
    return np.array([2*x,3])
    
print("gradiente_f: ", gradiente_f(-10,10))
f(-10,10) =  130 


eta = 0.1
x1 = x0 - eta * gradiente_f(x0[0],x0[1])
print("x, y :", x1, "\tz: ",f(x1[0],x1[1]), "\n")

x2 = x1 - eta * gradiente_f(x1[0],x1[1])
print("x, y :", x2, "\tz: ",f(x2[0],x2[1]), "\n")

x3 = x2 - eta * gradiente_f(x2[0],x2[1])
print("x, y :", x3, "\tz: ",f(x3[0],x3[1]), "\n")


#Ejemplo con más puntos

eta = 0.1
xi = np.array([x,y])
for i in range(20):
    xi = xi - eta * gradiente_f(xi[0],xi[1])
    print("x, y :", xi, "\tz: ",f(xi[0],xi[1]))

#Gráfico 3D


import plotly.graph_objs as go
import plotly.express as px

def f(x,y):
    return x*x + 3*y


def gradiente_f(x,y):
    return np.array([2*x,3])
    
    
x = -10
y = 10
eta = 0.1
xi = np.array([x,y])

x = []
y = []
z = []

for i in range(60):
    xi = xi - eta * gradiente_f(xi[0],xi[1])
    x.append(xi[0])
    y.append(xi[1])
    z.append(f(xi[0],xi[1]))
    
    
dataF = pd.DataFrame({"X":x, "Y": y, "Z": z})
#Imprimimos en consola solamente 10
print(dataF.head(n = 10))


#Gráfico
fig = px.scatter_3d(dataF, x='X', y='Y'z='Z',color_discrete_sequence=["red"])

xdata = np.arange(-10, 10, 0.1)
ydata = np.arange(-10, 10, 0.1)
X,Y = np.meshgrid(xdata,ydata)
Z = X**2 + 3*Y
fig.add_trace(go.Surface(
    x = X,
    y = Y,
    z = Z,
    opacity = .7, showscale = False,
    colorscale='Viridis'
))

fig.show()


#Descenso de Gradiente en un Problema de Clasificación
#Funciones Importantes

#########################################
     
# Ejemplo de optimización de una Función de Costo
# Basado en el trabajo de Mehreen Saeed
# https://stackabuse.com/gradient-descent-in-python-implementation-and-theory


# Se define la función gradient_descent(). En esta función, el ciclo termina cuando:

# 1) El número de iteraciones excede un valor máximo.

# 2) La diferencia entre los valores de la función entre dos iteraciones sucesivas cae por debajo de un cierto umbral.
     

# Los parámetros se actualizan en cada iteración de acuerdo con el gradiente de la función objetivo.
# La función recibe los siguientes parámetros:

# 1) max_iterations: Número máximo de iteraciones a ejecutar.

# 2) umbral: Se setiene si la diferencia en los valores de la función entre dos iteraciones sucesivas cae por debajo de este umbral.

# 3) w_init: Punto inicial desde donde comenzar el descenso del gradiente.

# 3) obj_func: Función que calcula la función objetivo.

# 5) grad_func: Función que calcula el gradiente de la función.

# 6) extra_param: Parámetros adicionales (si es necesario) para obj_func y grad_func.

# 7) learning_rate: Tamaño del paso para el descenso de gradiente. Debería estar en [0,1]

# 8) momentum: Impulso para usar. Debería estar en [0,1]

def gradient_descent(max_iterations,threshold,w_init,
                     obj_func,grad_func,extra_param = [],
                     learning_rate=0.05,momentum=0.8): 
    w = w_init
    w_history = w
    f_history = obj_func(w,extra_param)
    delta_w = np.zeros(w.shape)
    i = 0
    diff = 1.0e10
    
    while  i<max_iterations and diff>threshold:
        delta_w = -learning_rate*grad_func(w,extra_param) + momentum*delta_w
        w = w+delta_w
        
        # Almacena la historia of w y f
        w_history = np.vstack((w_history,w))
        f_history = np.vstack((f_history,obj_func(w,extra_param)))
        
        i+=1
        diff = np.absolute(f_history[-1]-f_history[-2])
    
    return w_history,f_history



# w es un vector de pesos y xy el vetor fila de datos (train_data, target)
def grad_mse(w,xy):
    (x,y) = xy
    (rows,cols) = x.shape
    
    # Calcula la salida
    o = np.sum(x*w,axis=1)
    diff = y-o
    diff = diff.reshape((rows,1))    
    diff = np.tile(diff, (1, cols))
    grad = diff*x
    grad = -np.sum(grad,axis=0)
    return grad


#  w es un vector de pesos y xy el vector fila de datos (train_data, target)
def mse(w,xy):
    (x,y) = xy
    
    # Calcula la salida usando el mse
    o = np.sum(x*w,axis=1)
    mse = np.sum((y-o)*(y-o))
    mse = mse/2
    return mse

#Ejemplo con los datos digitos_AMano.csv
#Este dataset consiste en una codificación de imágenes 8x8 pixéles de digitos escritos a mano. Cada fila es una imágen, es decir, un dígito. En estos datos encontramos únicamente registros para los dígitos 0 y #1, si desea obtener los datos completos puede acceder a ellos mediante la función load_digits() de la biblioteca sklearn.datasets.

#Para más información consulte la documentación.

# Para ilustrar el descenso de gradiente en un problema de clasificación,
#hemos elegido los conjuntos de datos de dígitos incluidos en sklearn.datasets.
# Cargamos los datos
datos = pd.read_csv("digitos_AMano.csv", header=0, index_col=None, decimal=".", sep = ";")
print(datos.shape)
datos.head()

#Separamos las variables predictoras de la variable a predecir

Y = datos["digito"].ravel()
X = datos.drop(columns=["digito"]).to_numpy()
#Ejemplo para graficar una imagen de los dígitos

# Graficas imágenes de los dígitos
fig, ax = plt.subplots(nrows=1, ncols=10, figsize = (10,8), dpi = 200, 
                       subplot_kw=dict(xticks=[], yticks=[]))
for i in np.arange(10):
    ax[i].imshow(X[i,:].reshape(8,8),cmap=plt.cm.gray)

# Separa train y test set
x_train, x_test, y_train, y_test = train_test_split(
                        X, Y, test_size=0.2, random_state=10)

# Agrega la columna de unos de al regresión (bias) en train and test
x_train = np.hstack((np.ones((y_train.size,1)),x_train))
x_test  = np.hstack((np.ones((y_test.size,1)),x_test))

# Inicializa los pesos y llama a gradient_descent
rand = np.random.RandomState(19)
w_init = rand.uniform(-1,1,x_train.shape[1])*.000001
w_history,mse_history = gradient_descent(100,0.1,w_init,
                              mse,grad_mse,(x_train,y_train),
                             learning_rate=1e-6,momentum=0.7)

# Grafica el MSE
fig, ax = plt.subplots(1,1, figsize = figsize, dpi = dpi)
ax.plot(np.arange(mse_history.size),mse_history)
ax.set_xlabel('Número de Iteración')
ax.set_ylabel('Error Cuadrático Medio')
ax.set_title('Descenso del gradiente para la función de costo - Ejemplo de Dígitos')

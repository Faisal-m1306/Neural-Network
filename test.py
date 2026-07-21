import numpy as np
import math
E = math.e





inputs = [1,2,3,2.5]
weights = [0.2, 0.8, -0.5, 1.0]
bias = 2

output = np.dot(weights, inputs) + bias
print(output)

X = [[1, 2, 3, 2.5],
      [2.0, 5.0, -1.0, 2.0],
      [-1.5, 2.7, 3.3, -0.8]
    ]


def create_data(points, classes):
    X=np.zeros((points*classes, 2))
    y=np.zeros(points*classes, dtype='uint8')
    for class_number in range(classes):
        ix = range(points*class_number, points*(class_number+1))
        r=np.linspace(0.0, 1, points)
        t= np.linspace(class_number*4, (class_number+1)*4, points)+np.random.randn(points)*0.2
        X[ix]=np.c_[r*np.sin(t*2.5), r*np.cos(t*2.5)]
        y[ix]=class_number
    return X, y


import matplotlib.pyplot as plt

X, y = create_data(100, 3)

plt.scatter(X[:,0], X[:,1])
plt.show()

plt.scatter(X[:,0], X[:,1], c=y, cmap="brg")
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import LinearLocator, FormatStrFormatter


def surf(functionPlot):

    x = np.arange(0, np.shape(functionPlot)[1], 1)
    y = np.arange(0, np.shape(functionPlot)[0], 1)
    xX, yY = np.meshgrid(x, y)

    # surface plot for functionPlot
    fig = plt.figure()  # creates space for a figure to be drawn

    # Uses a 3d projection as model is supposed to be 3D
    axes = fig.gca(projection='3d')

    # Plots the three-dimensional data consisting of x, y and z
    axes.plot_surface(xX, yY, np.abs(functionPlot))

    # Customize the z axis.
    axes.set_zlim(np.min(np.min(functionPlot)), np.max(np.max(functionPlot)))
    axes.zaxis.set_major_locator(LinearLocator(10))
    # A StrMethodFormatter is used automatically
    # axes.zaxis.set_major_formatter('{x:.02f}')
    axes.zaxis.set_major_formatter(FormatStrFormatter('%.02f'))

    # Add a color bar which maps values of colors.
    fig.colorbar(surf, shrink=0.1, aspect=5)

    # show command is used to visualize data plot
    plt.show()

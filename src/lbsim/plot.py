import matplotlib.pyplot as plt

x = range(5)
y = [a*a for a in x]

plt.errorbar(x,y,yerr=[1,2,3,4,5],fmt="o")
plt.legend()
plt.xlabel("x")
plt.ylabel("y")
plt.show()
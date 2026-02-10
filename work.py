import numpy  as np
# #question one
# # #let the matrix be A
A=np.array([[1 , 0.2 , 0.5],
            [0.2 , 1 , 0.8 ],
            [0.5 ,0.8 ,1]])
print("A:\n" ,A)
# # #(i) Compute an Inversion of the matrix (Transpose) 
A=np.array([[1,0.2 ,0.5],
   [0.2, 1 , 0.8],
   [0.5 ,0.8 ,1]])
A_T=A.T                     #A transponse of a matrix is obtained by interchanging rows and columns , T stands for transponse
print(A_T)
A_inv=np.linalg.inv(A)
print(A_inv)
  
 # #(ii) Computer the (determinant) of the matrix if possible
det_A=np.linalg.det(A)
print(det_A)              # The determinant of the matrix is 0.229999
  
# #(iii)Decompose the matrix
from scipy.linalg import lu
P, L, U =lu(A)
print("P matrix:\n",P)
print("L matrix:\n",L)
print("U matrix:\n",U)              # decomposition is the breaking of a matrix into smaller matrices that are easier to work with. I used the LU decomposition
   
# #(iv) Transform the matrix 
# #let the vector be v=[1 5 7]
v=np.array([[1],
   [5],
   [7]])
transformed_v=A.dot(v)
print(transformed_v)


# #Question Two:         
# #A company observes that the daily number of customer arrivals follows a Poisson distribution with an average of 5 customers per day.
# #(i) Generate 1,000 random samples from this Poisson distribution using Python.
lam=5
samples=np.random.poisson(lam,1000)
print(samples) 
# # #(ii) Calculate and print the mean and variance of the generated samples.
mean_val=np.mean(samples)
print(mean_val)
var_val=np.var(samples)
print(var_val)
# # #  Plot a histogram of the samples to visualize the distribution 
import matplotlib.pyplot as plt
plt.hist(samples, bins=range(min(samples), max(samples) +2 ))
plt.title("Histogram of Daily customer A rrival ( Poisson Distribution , lam=5)")
plt.xlabel("Number of Customer" )
plt.ylabel("Fequency")
plt.show()

#Question Three                                   
#Given an n-dim array with enteries: 25, 2, 5;                                                         
#1. Generate a numpy array x from the given entries
import numpy  as np
X=np.array([[25],
            [2],
            [5]]) 
print("X:\n" ,X)
#2. What is the shape of the array x 
print(X.shape)                        #The array X has 3 elements in one dimension (a vector)
#3. What is its transpose 
X=np.array([[25],
            [2],
            [5]])
X_T=X.T
print(X_T)                #The transponse is the same as the original array
#4. Compute its  Norm .
norm=np.linalg.norm(X)
print(norm)

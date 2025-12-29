import numpy as np
import matplotlib.pyplot as plt

''' DADOS DO EXEMPLO (Slide 19/85 - Concessão de Crédito)'''
# Variável X: Salário
raw_X = np.array([1500, 2000, 3000, 3300, 4200, 5500])

# Variável Y: Crédito Aprovado
y = np.array([16500, 18000, 28000, 33000, 49000, 52000])

# Transformando em matrizes coluna)
# Slide 62
y = y.reshape(-1, 1)
X_original = raw_X.reshape(-1, 1) # gráfico



'''1. PREPARAÇÃO (Slide 52/63)
 - Adicionamos a coluna de 1s (x0) para o termo independente (w0)
 - X passa a ser uma matriz [1, salario]'''

m = len(y) # Número de amostras (n)
X = np.c_[np.ones((m, 1)), X_original]
print(f"Matriz X (com x0=1):\n{X}\n")


'''2. MÉTODO DOS MÍNIMOS QUADRADOS (BATCH)
 - Slide 70: w = (X^T * X)^-1 * X^T * Y ''' 


print("Método dos Mínimos Quadrados")
# .T = Transposta
# @ = Multiplicação de Matriz
# np.linalg.inv() = Inversa
w_lote = np.linalg.inv(X.T @ X) @ X.T @ y

print(f"Pesos encontrados (w0, w1): \n{w_lote.flatten()}")
print(f"Equação: Crédito = {w_lote[0][0]:.2f} + {w_lote[1][0]:.2f} * Salário")
print("-" * 30 + "\n")


'''3. GRADIENTE DESCENDENTE
 - Slide 56: w = w + alpha * (1/n) * soma(erro * x)'''

print("Gradiente Descendente")
alpha = 0.0000001 
epochs = 1000     # Número de iterações

# Inicialização aleatória dos pesos w
w_grad = np.random.randn(2, 1)

for epoch in range(epochs):
    # 1. Calcular a predição (Slide 53)
    y_pred = X @ w_grad
    
    # 2. Calcular o erro (e_i = y - y_barrado Slide 26)
    # erro (Real - Predito)
    error = y - y_pred
    
    # 3. Atualizar os pesos
    # soma(e_i * x_i) == a X.T @ error
    gradiente = (1/m) * (X.T @ error)
    w_grad = w_grad + alpha * gradiente

print(f"Pesos finais (w0, w1): \n{w_grad.flatten()}")
print(f"Equação: Crédito = {w_grad[0][0]:.2f} + {w_grad[1][0]:.2f} * Salário")


'''VISUALIZAÇÃO'''

plt.scatter(raw_X, y, color='blue', marker='x', label='Dados Reais') # Pontos originais

# Traçar a reta do Método dos Mínimos Quadrados\
plt.plot(raw_X, X @ w_lote, color='black', linewidth=2, label='Regressão (Mínimos Quadrados)')

# Traçar a reta do Gradiente Descendente
plt.plot(raw_X, X @ w_grad, color='red', linestyle='--', label='Regressão (Gradiente)')

plt.xlabel('Salário (R$)')
plt.ylabel('Crédito (R$)')
plt.title('Regressão Linear: Salário vs Crédito')
plt.legend()
plt.grid(True)
plt.show()

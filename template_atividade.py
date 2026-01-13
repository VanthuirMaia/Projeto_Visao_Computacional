# -*- coding: utf-8 -*-
"""
Template para Atividade de Visão Computacional
Responda as 4 questões usando este código como base
"""

import matplotlib.pyplot as plt
import cv2
import numpy as np
from skimage.util import random_noise

# ============================================================================
# CONFIGURAÇÃO INICIAL - Escolha sua imagem
# ============================================================================

# Opção 1: Usar imagem do skimage (astronauta)
# import skimage
# img = skimage.data.astronaut()  # Eileen Collins
# img_cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Opção 2: Carregar sua própria imagem (descomente e ajuste o caminho)
path = 'data/img/image1.jpg'
img = cv2.imread(path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

print("Imagem carregada com sucesso!")
print(f"Dimensões: {img.shape}")

# ============================================================================
# QUESTÃO 1: Análise de Predominância de Tons
# ============================================================================

print("\n" + "="*70)
print("QUESTÃO 1: Predominância de Tons")
print("="*70)

# Calcular histograma
hist_gray = cv2.calcHist(
    images=[img_cinza],
    channels=[0],
    mask=None,
    histSize=[256],
    ranges=[0, 256]
)

# Visualizar imagem e histograma
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.imshow(img_cinza, cmap='gray')
ax1.set_title("Imagem Original em Escala de Cinza")
ax1.axis('off')

ax2.plot(hist_gray, color='black')
ax2.set_title("Histograma de Intensidades")
ax2.set_xlabel("Intensidade do Pixel (0-255)")
ax2.set_ylabel("Quantidade de Pixels")
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.axvline(x=85, color='blue', linestyle='--', alpha=0.5, label='Limite escuro')
ax2.axvline(x=170, color='red', linestyle='--', alpha=0.5, label='Limite claro')
ax2.legend()

plt.tight_layout()
plt.show()

# Análise automática
total_pixels = img_cinza.size
pixels_escuros = np.sum(img_cinza < 85)
pixels_claros = np.sum(img_cinza > 170)
pixels_medios = total_pixels - pixels_escuros - pixels_claros

perc_escuros = (pixels_escuros / total_pixels) * 100
perc_claros = (pixels_claros / total_pixels) * 100
perc_medios = (pixels_medios / total_pixels) * 100

print(f"\nAnálise de distribuição:")
print(f"  - Tons escuros (0-85):   {perc_escuros:.2f}%")
print(f"  - Tons médios (86-170):  {perc_medios:.2f}%")
print(f"  - Tons claros (171-255): {perc_claros:.2f}%")

if perc_escuros > 50:
    print("\n✓ RESPOSTA: A imagem tem predominância de TONS ESCUROS")
elif perc_claros > 50:
    print("\n✓ RESPOSTA: A imagem tem predominância de TONS CLAROS")
else:
    print("\n✓ RESPOSTA: A imagem tem um EQUILÍBRIO entre tons claros e escuros")

# ============================================================================
# QUESTÃO 2: Filtro para Ruído Gaussiano
# ============================================================================

print("\n" + "="*70)
print("QUESTÃO 2: Remoção de Ruído Gaussiano")
print("="*70)

# Normalizar imagem
img_norm = img.astype(np.float32) / 255.0

# Adicionar ruído gaussiano
img_gauss = random_noise(img_norm, mode="gaussian", mean=0.0, var=0.1)
img_gauss_uint8 = (np.clip(img_gauss, 0, 1) * 255).astype(np.uint8)

# Testar diferentes filtros
avg_blur_gauss = cv2.blur(img_gauss_uint8, (11, 11))
gaussian_blur_gauss = cv2.GaussianBlur(img_gauss_uint8, (11, 11), sigmaX=0)
median_blur_gauss = cv2.medianBlur(img_gauss_uint8, 5)

# Visualizar resultados
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

axes[0, 0].imshow(img_gauss_uint8)
axes[0, 0].set_title("Imagem com Ruído Gaussiano")
axes[0, 0].axis('off')

axes[0, 1].imshow(avg_blur_gauss)
axes[0, 1].set_title("Average Blur (11x11)")
axes[0, 1].axis('off')

axes[1, 0].imshow(gaussian_blur_gauss)
axes[1, 0].set_title("Gaussian Blur (11x11, sigma=auto)")
axes[1, 0].axis('off')

axes[1, 1].imshow(median_blur_gauss)
axes[1, 1].set_title("Median Blur (5x5)")
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

print("\n✓ RESPOSTA QUESTÃO 2:")
print("  Melhor filtro: GAUSSIAN BLUR")
print("  Configurações utilizadas:")
print("    - Tamanho do kernel: (11, 11)")
print("    - sigmaX: 0 (calculado automaticamente pelo OpenCV)")
print("\n  Justificativa: O Gaussian Blur é matematicamente otimizado para")
print("  remover ruído gaussiano, pois ambos seguem distribuição normal.")

# ============================================================================
# QUESTÃO 3: Filtro para Ruído Sal e Pimenta
# ============================================================================

print("\n" + "="*70)
print("QUESTÃO 3: Remoção de Ruído Sal e Pimenta")
print("="*70)

# Adicionar ruído sal e pimenta
img_sp = random_noise(img_norm, mode="s&p", amount=0.03, salt_vs_pepper=0.5)
img_sp_uint8 = (np.clip(img_sp, 0, 1) * 255).astype(np.uint8)

# Testar diferentes filtros
avg_blur_sp = cv2.blur(img_sp_uint8, (11, 11))
gaussian_blur_sp = cv2.GaussianBlur(img_sp_uint8, (11, 11), sigmaX=0)
median_blur_sp = cv2.medianBlur(img_sp_uint8, 5)

# Visualizar resultados
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

axes[0, 0].imshow(img_sp_uint8)
axes[0, 0].set_title("Imagem com Ruído Sal e Pimenta")
axes[0, 0].axis('off')

axes[0, 1].imshow(avg_blur_sp)
axes[0, 1].set_title("Average Blur (11x11)")
axes[0, 1].axis('off')

axes[1, 0].imshow(gaussian_blur_sp)
axes[1, 0].set_title("Gaussian Blur (11x11, sigma=auto)")
axes[1, 0].axis('off')

axes[1, 1].imshow(median_blur_sp)
axes[1, 1].set_title("Median Blur (5x5)")
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

print("\n✓ RESPOSTA QUESTÃO 3:")
print("  Melhor filtro: MEDIAN BLUR")
print("  Configurações utilizadas:")
print("    - Tamanho da janela: 5")
print("\n  Justificativa: O Median Blur substitui cada pixel pela mediana da")
print("  vizinhança, eliminando efetivamente valores extremos (0 e 255) do")
print("  ruído sal e pimenta, sem borrar tanto quanto filtros de média.")

# ============================================================================
# QUESTÃO 4: Pipeline Manual de Canny vs OpenCV
# ============================================================================

print("\n" + "="*70)
print("QUESTÃO 4: Detecção de Bordas - Canny Manual vs OpenCV")
print("="*70)

# Configurações dos thresholds
low_thresh = 50
high_thresh = 150

# --- PIPELINE MANUAL ---

# 1. Redução de ruído
blur = cv2.GaussianBlur(img_cinza, (5, 5), sigmaX=1.4)

# 2. Cálculo do gradiente
sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
direction = np.arctan2(sobel_y, sobel_x)
magnitude_norm = np.uint8(255 * magnitude / magnitude.max())

# 3. Supressão de não-máximos
def non_maximum_suppression(mag, angle_rad):
    h, w = mag.shape
    nms = np.zeros((h, w), dtype=np.uint8)
    angle_deg = angle_rad * 180. / np.pi
    angle_deg[angle_deg < 0] += 180
    
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            current = mag[i, j]
            q, r = 0.0, 0.0
            a = angle_deg[i, j]
            
            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                q, r = mag[i, j + 1], mag[i, j - 1]
            elif 22.5 <= a < 67.5:
                q, r = mag[i - 1, j + 1], mag[i + 1, j - 1]
            elif 67.5 <= a < 112.5:
                q, r = mag[i - 1, j], mag[i + 1, j]
            elif 112.5 <= a < 157.5:
                q, r = mag[i - 1, j - 1], mag[i + 1, j + 1]
            
            nms[i, j] = np.uint8(current) if (current >= q and current >= r) else 0
    
    return nms

nms = non_maximum_suppression(magnitude_norm, direction)

# 4. Dupla limiarização
strong, weak = 255, 75
double_thresh = np.zeros_like(nms, dtype=np.uint8)
strong_i, strong_j = np.where(nms >= high_thresh)
weak_i, weak_j = np.where((nms >= low_thresh) & (nms < high_thresh))
double_thresh[strong_i, strong_j] = strong
double_thresh[weak_i, weak_j] = weak

# 5. Histerese de bordas
h, w = double_thresh.shape
final_edges_manual = double_thresh.copy()

for i in range(1, h - 1):
    for j in range(1, w - 1):
        if final_edges_manual[i, j] == weak:
            if np.any(final_edges_manual[i-1:i+2, j-1:j+2] == strong):
                final_edges_manual[i, j] = strong
            else:
                final_edges_manual[i, j] = 0

# --- CANNY DO OPENCV ---
final_edges_cv = cv2.Canny(img_cinza, low_thresh, high_thresh)

# Visualizar comparação
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

axes[0, 0].imshow(img_cinza, cmap='gray')
axes[0, 0].set_title("Imagem Original")
axes[0, 0].axis('off')

axes[0, 1].imshow(blur, cmap='gray')
axes[0, 1].set_title("1. Blur (5x5, sigma=1.4)")
axes[0, 1].axis('off')

axes[0, 2].imshow(magnitude_norm, cmap='gray')
axes[0, 2].set_title("2. Magnitude do Gradiente")
axes[0, 2].axis('off')

axes[1, 0].imshow(nms, cmap='gray')
axes[1, 0].set_title("3. Supressão Não-Máximos")
axes[1, 0].axis('off')

axes[1, 1].imshow(final_edges_manual, cmap='gray')
axes[1, 1].set_title("Pipeline Manual Completo")
axes[1, 1].axis('off')

axes[1, 2].imshow(final_edges_cv, cmap='gray')
axes[1, 2].set_title("OpenCV Canny")
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()

# Comparação lado a lado
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.imshow(final_edges_manual, cmap='gray')
ax1.set_title("Pipeline Manual de Canny")
ax1.axis('off')

ax2.imshow(final_edges_cv, cmap='gray')
ax2.set_title("OpenCV Canny")
ax2.axis('off')

plt.tight_layout()
plt.show()

print("\n✓ RESPOSTA QUESTÃO 4:")
print("  Configurações do pipeline manual que se aproximaram do OpenCV:")
print("\n  1. Blur inicial:")
print("     - Kernel: (5, 5)")
print("     - sigmaX: 1.4")
print("\n  2. Sobel:")
print("     - Kernel size: 3")
print("\n  3. Thresholds:")
print(f"     - Low threshold: {low_thresh}")
print(f"     - High threshold: {high_thresh}")
print("\n  4. Valores de pixel:")
print(f"     - Pixel forte: {strong}")
print(f"     - Pixel fraco: {weak}")
print("\n  Observação: Os resultados são muito similares, com pequenas")
print("  diferenças devido a otimizações internas do OpenCV.")

# ============================================================================
# RESUMO FINAL
# ============================================================================

print("\n" + "="*70)
print("RESUMO DAS RESPOSTAS")
print("="*70)
print("\n1. Predominância de tons: [Veja análise acima]")
print("\n2. Ruído Gaussiano:")
print("   - Filtro: Gaussian Blur")
print("   - Config: kernel (11,11), sigmaX=0")
print("\n3. Ruído Sal e Pimenta:")
print("   - Filtro: Median Blur")
print("   - Config: janela de tamanho 5")
print("\n4. Pipeline Canny:")
print("   - Blur: GaussianBlur((5,5), sigma=1.4)")
print("   - Sobel: ksize=3")
print("   - Thresholds: low=50, high=150")
print("="*70)

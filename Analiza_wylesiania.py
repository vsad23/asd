import cv2
import numpy as np
import matplotlib.pyplot as plt
import rasterio
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


# KONFIGURACJA DANYCH

years = [1985, 1993, 2001, 2011]
rgb_files = {y: f'/media/{y}.png' for y in years}
multispectral_files = {y: f'/media/{y}api.tif' for y in years}

progi = {'VARI': 0.06, 'GLI': 0.08, 'VIGREEN': 0.05, 'NDVI': 0.4}
stats = {'vari': [], 'gli': [], 'vigreen': [], 'ndvi': []}


# CZĘŚĆ A: ANALIZA DLA ZDJĘĆ RGB

# Listy na obrazy do zbiorczych wykresów
equalized_images = []
rgb_indices_maps = {'VARI': [], 'GLI': [], 'VIGREEN': []}
rgb_binary_masks = {'VARI': [], 'GLI': [], 'VIGREEN': []}

for year in years:
    img_bgr = cv2.imread(rgb_files[year])
    if img_bgr is None: continue
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Equalizacja histogramu (wizualizacja)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    equalized_images.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))

    #Obliczanie indeksów wegetacji
    R, G, B = img_rgb[:,:,0].astype(float), img_rgb[:,:,1].astype(float), img_rgb[:,:,2].astype(float)
    eps = 1e-8
    vari = (G - R) / (G + R - B + eps)
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    vigreen = (G - R) / (G + R + eps)
    
    rgb_indices_maps['VARI'].append(vari)
    rgb_indices_maps['GLI'].append(gli)
    rgb_indices_maps['VIGREEN'].append(vigreen)

    # Zasięgi roślinności (obrazy binarne)
    m_vari = (vari > progi['VARI']).astype(np.uint8)
    m_gli = (gli > progi['GLI']).astype(np.uint8)
    m_vig = (vigreen > progi['VIGREEN']).astype(np.uint8)
    
    rgb_binary_masks['VARI'].append(m_vari)
    rgb_binary_masks['GLI'].append(m_gli)
    rgb_binary_masks['VIGREEN'].append(m_vig)
    
    # Statystyki do wykresów liniowych
    stats['vari'].append(np.mean(m_vari) * 100)
    stats['gli'].append(np.mean(m_gli) * 100)
    stats['vigreen'].append(np.mean(m_vig) * 100)

# WYŚWIETLANIE WYNIKÓW RGB 

# Zobrazowania po equalizacji
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Część A\n\nZobrazowania RGB po equalizacji histogramów", fontsize=16)
for i, year in enumerate(years):
    axes[i].imshow(equalized_images[i])
    axes[i].set_title(f"Rok {year}")
    axes[i].axis('off')
plt.show()

# Mapy indeksów VARI, GLI, VIGREEN
for idx in ['VARI', 'GLI', 'VIGREEN']:
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"\n\nMapy indeksu {idx}\n\n", fontsize=16)
    for i, year in enumerate(years):
        im = axes[i].imshow(rgb_indices_maps[idx][i], cmap='RdYlGn', vmin=-0.1, vmax=0.4)
        axes[i].set_title(f"{idx} - {year}")
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    plt.show()

# Binarne Zasięgi roślinności
for idx in ['VARI', 'GLI', 'VIGREEN']:
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"\n\nZasięgi roślinności - Maska binarna {idx}\n", fontsize=16)
    for i, year in enumerate(years):
        axes[i].imshow(rgb_binary_masks[idx][i], cmap='gray')
        axes[i].set_title(f"Maska {idx} - {year}")
        axes[i].axis('off')
plt.show()

# Wykresy zmian indeksów RGB w czasie
plt.figure(figsize=(10, 5))
plt.plot(years, stats['vari'], 'o-', label='VARI')
plt.plot(years, stats['gli'], 's-', label='GLI')
plt.plot(years, stats['vigreen'], '^-', label='VIGREEN')
plt.title("\n\nZmiana procentowa zalesienia (Indeksy RGB)\n")
plt.xlabel("Rok"); plt.ylabel("Procent powierzchni [%]"); plt.grid(True); plt.legend()
plt.show()


# CZĘŚĆ B: ANALIZA ZDJĘĆ WIELOSPEKTRALNYCH

ndvi_maps = []
ndvi_binary_masks = []

for year in years:
    try:
        with rasterio.open(multispectral_files[year]) as src:
            # Mapa NDVI (Kanał 3-Red, 4-NIR)
            red = src.read(3).astype(float)
            nir = src.read(4).astype(float)
            ndvi = (nir - red) / (nir + red + 1e-8)
            ndvi_maps.append(ndvi)
            
            # Mapa zasięgu roślinności (Binarna)
            m_ndvi = (ndvi > progi['NDVI']).astype(np.uint8)
            ndvi_binary_masks.append(m_ndvi)
            stats['ndvi'].append(np.mean(m_ndvi) * 100)
    except:
        ndvi_maps.append(np.zeros((100,100)))
        ndvi_binary_masks.append(np.zeros((100,100)))
        stats['ndvi'].append(0)


# Mapy NDVI
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Część B\n\nMapy indeksu NDVI", fontsize=16)
for i, year in enumerate(years):
    im = axes[i].imshow(ndvi_maps[i], cmap='RdYlGn', vmin=-0.2, vmax=0.8)
    axes[i].set_title(f"\n\nNDVI - {year}")
    plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
plt.show()

# Mapy zasięgu roślinności NDVI (Binarne)
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("\n\nZasięgi roślinności - Maska binarna NDVI\n", fontsize=16)
for i, year in enumerate(years):
    axes[i].imshow(ndvi_binary_masks[i], cmap='gray')
    axes[i].set_title(f"\n\nMaska NDVI - {year}\n\n")
    axes[i].axis('off')
plt.show()

# Wykres zmian zakresu roślinności w czasie (NDVI)
plt.figure(figsize=(10, 5))
plt.plot(years, stats['ndvi'], 'D-', color='darkgreen', linewidth=2, label='NDVI')
plt.title("\n\nZmiana procentowa zalesienia (Indeks NDVI)\n")
plt.xlabel("Rok"); plt.ylabel("Procent powierzchni [%]"); plt.grid(True); plt.legend()
plt.show()

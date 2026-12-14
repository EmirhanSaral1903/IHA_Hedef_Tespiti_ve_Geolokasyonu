# Yöntem: kolinearite, DEM kesişimi ve kovaryans yayılımı

## 1. Koordinat sistemleri ve dönüşüm zinciri

| Sembol | Sistem | Eksenler |
|---|---|---|
| e | ECEF (WGS-84) | — |
| n | Yerel NED, İHA'nın nominal konumunda | Kuzey, Doğu, Aşağı |
| b | Gövde | x ileri, y sağ, z aşağı |
| g | Gimbal | x optik eksen, y sağ, z aşağı |
| c | Kamera (OpenCV) | x sağ, y aşağı, z optik eksen |

$$R_{nc} = \underbrace{R_z(\psi)R_y(\theta)R_x(\phi)}_{R_{nb}}\;\underbrace{R_z(\alpha)R_y(\beta)R_x(\gamma)}_{R_{bg}}\;R_{gc}\;\underbrace{R_z(b_z)R_y(b_y)R_x(b_x)}_{\text{boresight}}$$

$R_{gc}$ sabit bir eksen permütasyonu; $\beta=-90^\circ$ nadir bakış. Boresight, sensörün gimbal
üzerindeki küçük montaj hatası (YKN ile kalibre edilir, bkz. §5).

## 2. Kolinearite denklemleri

Kamera merkezi $X_0$, yer noktası $X$, $M = R_{nc}^\top$ ve satırları $m_i$ olmak üzere ideal
(distorsiyonsuz) piksel:

$$u = c_x + f_x\,\frac{m_1\cdot(X-X_0)}{m_3\cdot(X-X_0)},\qquad v = c_y + f_y\,\frac{m_2\cdot(X-X_0)}{m_3\cdot(X-X_0)}$$

Ham dedektör pikseli önce Brown-Conrady modeliyle (k1, k2, p1, p2, k3) iteratif olarak
distorsiyondan arındırılır.

Tek görüntüden ters çözüm bir serbestlik derecesi (ışın boyunca ölçek) bırakır:

$$X(s) = X_0 + s\,r,\qquad r = R_{nc}\begin{bmatrix}(u-c_x)/f_x\\ (v-c_y)/f_y\\ 1\end{bmatrix}$$

$s$, arazi kısıtı $g(X) = h_{\text{elips}}(X) - \text{DEM}(\varphi,\lambda) - b_{\text{DEM}} = 0$ ile belirlenir
(monoplotting).

## 3. Işın-DEM kesişimi

* Alt sınır: ışın, DEM'in en yüksek noktasının altına inmeden araziye değemez →
  $s_{lo} = (h_0 - h_{max})/r_d$.
* $s_{lo}$'dan itibaren DEM aralığının yarısı adımla vektörel tarama; ilk işaret değişimi
  bulunduğunda Brent yöntemiyle $10^{-6}$ m'ye yakınsama. Böylece **ilk** kesişim (gölgede kalan
  arka yamaç değil) bulunur.
* Yükseklikler her örnekte NED → ECEF → jeodezik dönüşümüyle hesaplanır: dünya eğriliği
  yaklaşık değil, tam (3 km'de ~0.7 m, 30 km'de ~70 m).
* DEM'ler elipsoidal yükseklik döndürür. SRTM/GLO-30 ortometriktir (EGM96/EGM2008);
  $h = H + N$ ile jeoid ondülasyonu eklenmelidir. Türkiye'de $N \approx 30$–$40$ m; unutulursa
  $N/\tan(\text{depresyon})$ kadar yatay hata (30° depresyonda ~60 m) oluşur.

## 4. Kovaryans yayılımı

Parametre vektörü (20 eleman):

| Grup | Parametreler |
|---|---|
| GNSS konumu | $\delta N, \delta E, \delta D$ |
| Platform yönelimi | yalpa, yunuslama, sapma |
| Gimbal | pan, tilt, roll (enkoder) |
| Boresight | $b_x, b_y, b_z$ |
| Piksel | $u, v$ (tespit kutusundan) |
| İç yöneltme | $f_x, f_y, c_x, c_y$ (kalibrasyondan) |
| DEM | düşey sapma |
| Zaman senkronu | $\delta t$ (görüntü-telemetri) |

### Analitik Jacobian (kapalı fonksiyon türevi)

$T = X_0 + s\,r$ ve $g(T) = b_{\text{DEM}}$. Diferansiyel alınırsa ($n = \nabla g$):

$$n^\top(\delta X_0 + \delta s\, r + s\,\delta r) = \delta b \;\Rightarrow\;
\delta T = P\,(\delta X_0 + s\,\delta r) + \frac{r}{n^\top r}\,\delta b,\qquad
P = I - \frac{r\,n^\top}{n^\top r}$$

* $P$: görüş hattı boyunca arazi teğet düzlemine **eğik izdüşüm**. $n^\top r \to 0$ (sıyırma
  açısı veya İHA'dan uzaklaşan yamaç) olduğunda $P$ patlar: geolokasyonun kötüleşmesinin
  geometrik nedeni budur.
* $n$ tam olarak hesaplanır: $\nabla h_{\text{elips}}$ hedefteki elipsoid normali,
  DEM kısmı ise bilineer yüzeyin hedefteki eğimi (m/m).
* $\delta r$ açılar için dönme matrislerinin analitik türevleriyle ($\partial R_x/\partial\phi$ vb.,
  önek/sonek çarpımlarıyla $O(n)$), iç yöneltme ve piksel için doğrudan.
* Zaman senkronu sütunu: $J_{\delta t} = J_{X_0} v + J_{\text{att}}\,\dot{\Theta} + J_{\text{gimbal}}\,\dot{\Gamma}$.

$$C_T = J\,\Sigma\,J^\top$$

Sonuç hedefin kendi yerel NED sistemine döndürülür (referans ile hedef arasındaki
çekül sapması). Analitik Jacobian merkezi farklar ile $\sim 10^{-7}$ göreli hatayla örtüşür
(`tests/test_geometry.py`).

### Doğrulama: Unscented dönüşüm ve Monte Carlo

Aynı doğrusal olmayan model (`Geolocator.geolocate`) üç kestiriciyi de besler:
doğrusal (gerçek zamanlı, ~1 ms), UT ($2n+1 = 41$ sigma noktası) ve Monte Carlo (referans).

### Hata elipsi ve dairesel hatalar

* %95 elips: $C_{NE}$'nin öz değer ayrışımı, ölçek $k=\sqrt{\chi^2_2(0.95)} = 2.448$
  (1-B değer olan 1.96 **değil**). Azimut: büyük eksenin kuzeyden saat yönünde açısı.
* CEP / CE90: kapalı formül yok; öz-eksen sisteminde küçük eksene koşullandırılmış 1-B
  integral, $z = z_{max}\sin\varphi$ dönüşümü ve 96 noktalı Gauss-Legendre ile kesin değer.
  Yaygın $0.59(\sigma_1+\sigma_2)$ yaklaşımı eğik görüntülemenin uzamış elipslerinde hatalıdır.
* LE90 $= 1.645\,\sigma_D$.

### Hata bütçesi

$\Sigma$ grup-blok-köşegen ise $C_T = \sum_g J_g \Sigma_{gg} J_g^\top$; her grubun yatay
varyansa katkısı ayrı raporlanır. Bu, "hangi sensörü iyileştirmeliyim?" sorusunun cevabıdır.

## 5. Kalibrasyon

* **İç yöneltme:** `cv2.calibrateCameraExtended`; $f_x, f_y, c_x, c_y$ standart sapmaları
  hata modeline doğrudan girer. Dar görüş açılı (≤30°) lenslerde $k_3$ gözlemlenemez
  (σ ≫ değer) ve sabitlenmelidir.
* **Boresight:** Bilinen YKN'lerin kolinearite ile tahmin edilen pikselleri ile ölçülen pikseller
  arasındaki fark, 3 küçük açı üzerinden Levenberg-Marquardt ile minimize edilir;
  kovaryans $s^2 (J^\top J)^{-1}$. Optik eksen etrafındaki dönme ($b_z$) yalnızca görüntü
  merkezinden uzak YKN'lerle gözlemlenebilir, bu yüzden σ'sı daha büyük çıkar.

## 6. Tespit pikseli ve piksel kovaryansı

Kara hedefleri için kutunun **alt-orta** noktası (araziyle temas noktası) kullanılır; kutu
merkezi ışını yerden yükseltir ve hedefi İHA'dan uzağa kaydırır. Piksel kovaryansı
$\sigma^2 = \sigma_0^2 + (k\cdot\text{boyut})^2$ ile kutu boyutuna bağlıdır ve
distorsiyon düzeltmesinin Jacobian'ı ile ideal piksele taşınır.

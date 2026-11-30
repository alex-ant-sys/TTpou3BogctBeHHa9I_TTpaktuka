import io
import numpy as np
from PIL import Image, ImageFilter
from scipy.fft import dct, idct
from scipy import signal
def DCT2(block): return dct(dct(block.T, norm='ortho').T, norm='ortho') #Двумерное дискретное косинусное преобразование блока.
def IDCT2(block): return idct(idct(block.T, norm='ortho').T, norm='ortho') # Обратное двумерное дискретное косинусное преобразование блока.
def GenerateSyntheticImage(width=512,height=512,seed=42):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[0:height, 0:width].astype(float)
    base=128.0+35.0*np.sin(x/45.0)+28.0*np.cos(y/55.0)
    r=np.sqrt((x-width/2.0)**2+(y-height/2.0)**2)
    shapes=30.0*np.sin(r/12.0)/(1.0+r/80.0)
    texture=15.0*np.sin((x+y)/18.0)*np.cos((x-y)/22.0)
    fine_noise=rng.normal(0.0,3.5,(height,width))
    return Image.fromarray(np.clip(np.rint(base+shapes+texture+fine_noise), 0, 255).astype(np.uint8),mode='L')
def GenerateSyntheticAudio(duration=2.5,sample_rate=44100,seed=42):
    n_samples=int(duration*sample_rate)
    t=np.arange(n_samples)/float(sample_rate)
    f0=130.0+3.0*np.sin(2.0*np.pi*5.2*t)
    phase=2.0*np.pi*np.cumsum(f0)/sample_rate
    harmonics=np.zeros(n_samples,dtype=float)
    for k in range(1,15): amplitude=(1.0/k)**0.85; harmonics+=amplitude*np.sin(k*phase)
    formant_sos=[]
    for fc, bw in [(600,80), (1100,100), (2500,140)]: q=fc/bw; b,a=signal.iirpeak(fc,q,fs=sample_rate); harmonics+=0.4*signal.lfilter(b,a,harmonics)
    envelope=np.ones(n_samples,dtype=float)
    attack,decay=int(0.08*sample_rate),int(0.12*sample_rate)
    envelope[:attack]=np.linspace(0.0,1.0,attack)
    envelope[-decay:]=np.linspace(1.0,0.0,decay)
    audio=harmonics*envelope
    max_val=np.max(np.abs(audio))
    if max_val>0: audio=0.85*(audio/max_val)
    return audio
def EmbedImageDCT(image,bits,delta=20.0,coord=(3,2)):
    if image.mode=='RGB': y,cb,cr=image.convert('YCbCr').split(); img_plane=np.asarray(y,dtype=float).copy()
    else: img_plane=np.asarray(image.convert('L'), dtype=float).copy()
    bits=np.asarray(bits,dtype=np.uint8).ravel()
    h,w=img_plane.shape
    blocks_h=h//8
    blocks_w=w//8
    if len(bits)>blocks_h*blocks_w: raise ValueError(f"Емкость изображения ({blocks_h*blocks_w} блоков) меньше длины ЦВЗ ({len(bits)} бит)")
    u,v=coord
    for idx,b in enumerate(bits):
        by,bx=(idx//blocks_w)*8,(idx%blocks_w)*8
        block=img_plane[by:by+8,bx:bx+8]
        c=DCT2(block); val=c[u, v]
        q=np.round((val-(b*delta/2.0))/delta)
        c[u,v]=q*delta+(b*delta/2.0)
        img_plane[by:by+8,bx:bx+8]=IDCT2(c)
    res_y=np.clip(np.rint(img_plane), 0, 255).astype(np.uint8)
    if image.mode=='RGB': marked_y=Image.fromarray(res_y, mode='L'); return Image.merge('YCbCr', (marked_y, cb, cr)).convert('RGB')
    else: return Image.fromarray(res_y, mode='L')
def DecodeImageDCT(image, nbits, delta=20.0, coord=(3, 2)):
    if image.mode=='RGB': img_plane=np.asarray(image.convert('YCbCr').split()[0], dtype=float)
    else: img_plane=np.asarray(image.convert('L'), dtype=float)
    h,w=img_plane.shape; blocks_w=w//8; u,v=coord
    extracted=[]
    for idx in range(nbits):
        by,bx=(idx // blocks_w)*8,(idx % blocks_w)*8
        block=img_plane[by:by+8, bx:bx+8]
        c=DCT2(block); val=c[u,v]
        dist_0=np.abs(val-(np.round(val/delta)*delta))
        dist_1=np.abs(val-(np.round((val-delta/2.0)/delta)*delta+delta/2.0))
        bit=0 if dist_0<=dist_1 else 1
        extracted.append(bit)
    return np.array(extracted, dtype=np.uint8)
def EmbedAudioDSSS(signal_data, bits, chip_len=2048, alpha=0.012, seed=2026):
    x=np.asarray(signal_data, dtype=float).copy()
    bits=np.asarray(bits, dtype=np.uint8).ravel()
    total_required=len(bits)*chip_len
    if len(x)<total_required: raise ValueError(f"Длина аудиосигнала ({len(x)}) недостаточна для внедрения {len(bits)} бит (требуется {total_required})")
    rng=np.random.default_rng(seed)
    for i,b in enumerate(bits):
        pn=rng.choice([-1.0,1.0], size=chip_len)
        polar_bit=(1.0 if b==1 else -1.0)
        start=i*chip_len; end=start+chip_len
        x[start:end]+=alpha*polar_bit*pn
    return np.clip(x, -1.0, 1.0)
def DecodeAudioDSSS(signal_data, nbits, chip_len=2048, seed=2026, sample_rate=44100):
    x=np.asarray(signal_data, dtype=float)
    rng=np.random.default_rng(seed)
    b,a=signal.butter(4, 2500.0, btype='high', fs=sample_rate)
    x_filt=signal.filtfilt(b, a, x)
    extracted=[]
    for i in range(nbits):
        pn=rng.choice([-1.0,1.0],size=chip_len)
        pn_filt=signal.filtfilt(b,a,pn)
        start=i*chip_len; end=start+chip_len; segment=x_filt[start:end]
        corr=np.dot(segment,pn_filt); extracted.append(1 if corr>=0.0 else 0)
    return np.array(extracted, dtype=np.uint8) # Высокочастотный фильтр Баттерворта для подавления автокорреляции речевого контейнера
def calc_psnr(orig,marked):
    a=np.asarray(orig, dtype=float)
    b=np.asarray(marked, dtype=float)
    MSE=np.mean((a-b)**2)
    if MSE==0.0: return float('inf')
    return float(10.0*np.log10(255.0**2/MSE)) # Пиковое отношение сигнал/шум (PSNR) в дБ для изображений.
def calc_ssim(orig, marked):
    a=np.asarray(orig.convert('L') if hasattr(orig, 'convert') else orig, dtype=float)
    b=np.asarray(marked.convert('L') if hasattr(marked, 'convert') else marked, dtype=float) 
    c1,c2=(0.01*255.0)**2,(0.03*255.0)**2
    mu_a,mu_b=np.mean(a),np.mean(b)
    sigma_a_sq=np.var(a)
    sigma_b_sq=np.var(b)
    sigma_ab=np.mean((a-mu_a)*(b-mu_b))
    return float( (2.0*mu_a*mu_b+c1) * (2.0*sigma_ab+c2) / (mu_a**2+mu_b**2+c1) / (sigma_a_sq+sigma_b_sq+c2) ) # Индекс структурного сходства (SSIM) для градаций серого.
def calc_snr(orig, marked):
    noise=np.asarray(orig,dtype=float)-np.asarray(marked,dtype=float)
    p_signal=np.sum(np.asarray(orig,dtype=float)**2)
    p_noise=np.sum(noise**2)
    if p_noise==0.0: return float("inf")
    return float(10.0*np.log10(p_signal/p_noise)) # Отношение сигнал/шум (SNR) в дБ для аудиосигналов.
def calc_ber(orig_bits, dec_bits): return float(np.mean( np.asarray(orig_bits).ravel() != np.asarray(dec_bits).ravel() )) # Коэффициент битовой ошибки (Bit Error Rate, BER).
def calc_nc(orig_bits, dec_bits):
    a=2.0*np.asarray(orig_bits,dtype=float).ravel()-1.0
    b=2.0*np.asarray(dec_bits,dtype=float).ravel()-1.0
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    if norm==0.0: return 0.0
    return float(np.dot(a, b)/norm) # Нормированная взаимная корреляция (Normalized Correlation, NC).
def attack_jpeg(image,quality=75):
    buf=io.BytesIO(); image.save(buf,format='JPEG',quality=quality); buf.seek(0)
    return Image.open(buf).copy() # Сжатие JPEG изображения.
def attack_gaussian_noise(image, sigma=10.0, seed=123):
    rng=np.random.default_rng(seed)
    arr=np.asarray(image, dtype=float); noise=rng.normal(0.0,sigma,arr.shape)
    noisy=np.clip(np.rint(arr+noise),0,255).astype(np.uint8)
    return Image.fromarray(noisy, mode=image.mode) # Добавление аддитивного гауссова шума к изображению.
def attack_median_blur(image, size=3): return image.filter(ImageFilter.MedianFilter(size=size)) #Медианная пространственная фильтрация изображения.
def attack_gaussian_blur(image, radius=1.0): return image.filter(ImageFilter.GaussianBlur(radius=radius)) #Гауссово размытие изображения.
def attack_crop(image, crop_ratio=0.1):
    w,h=image.size
    dx,dy=int(w*crop_ratio/2.0),int(h*crop_ratio/2.0)
    cropped=image.crop((dx, dy, w-dx, h-dy))
    return cropped.resize((w, h),Image.Resampling.BILINEAR) # Геометрическое кадрирование (вырезка границы) с восстановлением размера.
def attack_awgn(audio_signal, snr_db=20.0, seed=123):
    rng=np.random.default_rng(seed)
    x=np.asarray(audio_signal, dtype=float)
    noise=rng.normal(0.0, np.sqrt(np.mean(x**2)/(10.0**(snr_db/10.0))), len(x))
    return x+noise # Добавление аддитивного белого гауссова шума (AWGN) с заданным SNR.
def attack_lowpass(audio_signal, sample_rate=44100, cutoff_hz=4000.0): return signal.sosfilt(signal.butter(4,cutoff_hz,btype='low',fs=sample_rate,output='sos'), audio_signal) # Низкочастотная фильтрация Баттерворта 4-го порядка.
def attack_gain(audio_signal, factor=1.2): return np.clip(audio_signal*factor,-1.0,1.0) # Изменение уровня усиления (громкости) аудиосигнала.

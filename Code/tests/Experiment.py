import sys
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from scipy.fft import dct
root_dir=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root_dir/"functions")) # Функции в файлах .py, аходящиеся в директории functions
from WatermarkFunctions import *
# Шрифт NewComputerModernSans10-Regular
font_path=Path(__file__).resolve().parent/"NewCM10-Regular.ttf"; matplotlib.font_manager.fontManager.addfont(str(font_path)); font_name=matplotlib.font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':[font_name], 'font.size':13, 'axes.labelsize':13, 'axes.titlesize':14,'xtick.labelsize':12, 'ytick.labelsize':12, 'legend.fontsize':12,
                     'figure.titlesize':14, 'grid.linestyle':'--', 'grid.alpha':0.7, 'figure.facecolor':'#FFFFFF', 'axes.facecolor':'#FFFFFF', 'savefig.facecolor':'#FFFFFF', 'axes.edgecolor':'#333333', 'grid.color':'#D0D0D0'})
matplotlib.use('Agg')
def Text_Binary(text):
    bytes_data,bits=text.encode('ascii'),[]
    for byte in bytes_data:
        for shift in range(7,-1,-1): bits.append((byte>>shift)&1)
    return np.array(bits,dtype=np.uint8)
def Binary_Text(bits):
    chars=[]
    for i in range(0,len(bits),8):
        byte_bits,val=bits[i:i+8],0
        for b in byte_bits: val=(val<<1) | int(b)
        chars.append(chr(val))
    return "".join(chars)
def CreateArchitectureDiagram(output_path):
    fig,ax=plt.subplots(figsize=(11,6),dpi=300); ax.axis('off')
    # Стили блоков
    box_kw=dict(boxstyle="round,pad=0.5",facecolor="#F8F9FA",edgecolor="#2C3E50",linewidth=1.5)
    box_blue=dict(boxstyle="round,pad=0.5",facecolor="#EBF5FB",edgecolor="#2980B9",linewidth=1.5)
    box_green=dict(boxstyle="round,pad=0.5",facecolor="#EAFAF1",edgecolor="#27AE60",linewidth=1.5)
    box_orange=dict(boxstyle="round,pad=0.5",facecolor="#FEF9E7",edgecolor="#D35400",linewidth=1.5)
    arrow_kw=dict(arrowstyle="->", color="#2C3E50", lw=1.5)
    # Блоки верхнего уровня (Графика)
    ax.text(0.12,0.85,"Сгенерированное\nизображение\n(512x512)",ha="center",va="center",bbox=box_kw)
    ax.text(0.38,0.85,"Блочное ДКП 8x8\nи квантование QIM\n(коэффициент 3,2)",ha="center",va="center",bbox=box_blue)
    ax.text(0.65,0.85,"Канал передачи\nи атаки: JPEG,\nшум, фильтрация",ha="center",va="center",bbox=box_orange)
    ax.text(0.90,0.85,"Слепой детектор\nОценка метки,\nPSNR, SSIM, BER",ha="center",va="center",bbox=box_green)
    # Стрелки графической цепочки
    ax.annotate("",xy=(0.25, 0.85),xytext=(0.20, 0.85),arrowprops=arrow_kw)
    ax.annotate("",xy=(0.53, 0.85),xytext=(0.49, 0.85),arrowprops=arrow_kw)
    ax.annotate("",xy=(0.78, 0.85),xytext=(0.74, 0.85),arrowprops=arrow_kw)
    # Центральный блок ключевой информации
    ax.text(0.38,0.50,"Цифровой водяной знак (ЦВЗ)\nБинарный код идентификатора\nКлюч генератора ПСП (Seed)", ha="center", va="center", bbox=box_kw)
    ax.annotate("",xy=(0.38, 0.77),xytext=(0.38, 0.58),arrowprops=arrow_kw); ax.annotate("",xy=(0.38, 0.23),xytext=(0.38, 0.42),arrowprops=arrow_kw)
    ax.annotate("",xy=(0.90, 0.77),xytext=(0.49, 0.52),arrowprops=dict(arrowstyle="->",color="#7F8C8D",lw=1.2,ls="--"))
    ax.annotate("",xy=(0.90, 0.23),xytext=(0.49, 0.48),arrowprops=dict(arrowstyle="->",color="#7F8C8D",lw=1.2,ls="--"))
    # Блоки нижнего уровня (Аудио)
    ax.text(0.12,0.15,"Сгенерированный\nаудиосигнал\n(44.1 кГц)",ha="center",va="center",bbox=box_kw)
    ax.text(0.38,0.15,"Расширение спектра\nDSSS-модуляция\n(чип=2048)",ha="center",va="center",bbox=box_blue)
    ax.text(0.65,0.15,"Аудиоканал\nШум AWGN, срез ВЧ,\nизменение громкости",ha="center",va="center",bbox=box_orange)
    ax.text(0.90,0.15,"Корреляционный\nдетектор\nSNR, NC, BER",ha="center",va="center",bbox=box_green)
    # Стрелки аудиоцепочки
    ax.annotate("",xy=(0.25, 0.15),xytext=(0.20, 0.15),arrowprops=arrow_kw)
    ax.annotate("",xy=(0.53, 0.15),xytext=(0.49, 0.15),arrowprops=arrow_kw)
    ax.annotate("",xy=(0.78, 0.15),xytext=(0.74, 0.15),arrowprops=arrow_kw)
    plt.tight_layout(); plt.savefig(output_path, dpi=300); plt.close()
def main():
    fig_dir,results_dir=root_dir/"fig",root_dir/"results"; fig_dir.mkdir(exist_ok=True); results_dir.mkdir(exist_ok=True); secret_text="VolSU5"; bits=Text_Binary(secret_text); nbits=len(bits)
    print(f"Полезная нагрузка: '{secret_text}' ({nbits} бит)\nГенерация синтетических медиаконтейнеров...")
    host_img,host_audio=GenerateSyntheticImage(512,512),GenerateSyntheticAudio(duration=2.5,sample_rate=44100,seed=42)
    CreateArchitectureDiagram(fig_dir/"method_architecture.png")
    print("Внедрение ЦВЗ в изображение..."); delta_val,coord_val=20.0,(3,2)
    marked_img=EmbedImageDCT(host_img,bits,delta=delta_val,coord=coord_val)
    dec_bits_clean=DecodeImageDCT(marked_img, nbits, delta=delta_val, coord=coord_val)
    psnr_clean,ssim_clean,ber_clean,nc_clean=calc_psnr(host_img,marked_img),calc_ssim(host_img,marked_img),calc_ber(bits,dec_bits_clean),calc_nc(bits,dec_bits_clean)
    print(f"Изображение (штатный режим): PSNR={psnr_clean:.3f} дБ, SSIM={ssim_clean:.4f}, BER={ber_clean}, NC={nc_clean:.4f}"); fig,axes=plt.subplots(2,2,figsize=(10,9),dpi=300)
    axes[0,0].imshow(host_img, cmap='gray'); axes[0,0].set_title("а) Исходное сгенерированное изображение"); axes[0,0].axis('off')
    axes[0,1].imshow(marked_img, cmap='gray'); axes[0,1].set_title("б) Маркированное изображение (с ЦВЗ)"); axes[0,1].axis('off')
    diff=np.abs(np.asarray(host_img, dtype=float)-np.asarray(marked_img, dtype=float))
    diff_vis=np.clip(diff*15.0,0,255).astype(np.uint8)
    axes[1,0].imshow(diff_vis, cmap='hot'); axes[1,0].set_title("в) Разностная карта ошибки (x15)"); axes[1,0].axis('off')
    im_dct=axes[1,1].imshow(np.log10(np.abs(DCT2(np.asarray(marked_img, dtype=float)[:8,:8]))+1.0),cmap='viridis')
    axes[1,1].set_title("г) Логарифмический спектр ДКП блока 8x8")
    axes[1,1].scatter([coord_val[1]], [coord_val[0]], color='red', s=80, marker='o', label='Коэффициент (3,2)')
    axes[1,1].legend(loc='upper right',framealpha=0.9)
    fig.colorbar(im_dct,ax=axes[1, 1],fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(fig_dir/"image_watermark_analysis.png", dpi=300); plt.close()
    jpeg_qualities,jpeg_bers,jpeg_psnrs=[i for i in range(90,29,-10)],[],[]
    for q in jpeg_qualities:
        att=attack_jpeg(marked_img, quality=q)
        dec=DecodeImageDCT(att, nbits, delta=delta_val, coord=coord_val)
        jpeg_bers.append(calc_ber(bits, dec))
        jpeg_psnrs.append(calc_psnr(host_img, att))
    noise_sigmas,noise_bers,noise_psnrs=[i for i in range(0,25,4)],[],[]
    for sig in noise_sigmas:
        att=attack_gaussian_noise(marked_img,sigma=sig,seed=123); dec=DecodeImageDCT(att,nbits,delta=delta_val,coord=coord_val)
        noise_bers.append(calc_ber(bits, dec)); noise_psnrs.append(calc_psnr(host_img, att))
    fig,(ax1, ax2)=plt.subplots(1,2,figsize=(11,4.8),dpi=300)
    ax1.plot(jpeg_qualities, jpeg_bers, marker='o', color='#2980B9', lw=2, label='Битовая ошибка (BER)'); ax1.set_xlabel('Качество сжатия JPEG (Q)'); ax1.set_ylabel('Коэффициент ошибок BER')
    ax1.set_title('Устойчивость к JPEG-компрессии'); ax1.set_ylim(-0.02, 0.45); ax1.grid(True); ax1.legend()
    ax2.plot(noise_sigmas, noise_bers, marker='s', color='#C0392B', lw=2, label='Битовая ошибка (BER)')
    ax2.set_xlabel('СКО гауссова шума $\\sigma$'); ax2.set_ylabel('Коэффициент ошибок BER'); ax2.set_title('Устойчивость к аддитивному шуму'); ax2.set_ylim(-0.02, 0.45); ax2.grid(True); ax2.legend()
    plt.tight_layout(); plt.savefig(fig_dir/"image_robustness_curves.png",dpi=300); plt.close()
    chip_len,alpha_val,key_val,sample_rate_val=2048,0.016,2026,44100
    marked_audio=EmbedAudioDSSS(host_audio, bits, chip_len=chip_len, alpha=alpha_val, seed=key_val)
    dec_audio_clean=DecodeAudioDSSS(marked_audio, nbits, chip_len=chip_len, seed=key_val, sample_rate=sample_rate_val)
    snr_clean,ber_audio_clean,nc_audio_clean=calc_snr(host_audio,marked_audio),calc_ber(bits,dec_audio_clean), calc_nc(bits,dec_audio_clean)
    print(f"Аудиосигнал (штатный режим): SNR={snr_clean:.2f} дБ, BER={ber_audio_clean}, NC={nc_audio_clean:.4f}")
    fig,(ax_w,ax_c)=plt.subplots(2,1,figsize=(10, 6.5),dpi=300)
    t_plot_ms=np.arange(1200)/float(sample_rate_val)*1000
    ax_w.plot(t_plot_ms,host_audio[4000:5200],label='Исходный сигнал',color='#2C3E50',lw=1.5)
    ax_w.plot(t_plot_ms,marked_audio[4000:5200],label='Маркированный сигнал',color='#E74C3C',lw=1.2,ls='--'); ax_w.set_xlabel('Время (мс)'); ax_w.set_ylabel('Амплитуда')
    ax_w.set_title('Осциллограмма синтетического аудиоконтейнера до и после маркировки'); ax_w.legend(loc='upper right'); ax_w.grid(True)
    from scipy import signal as sp_signal
    b_hp,a_hp=sp_signal.butter(4,2500,btype='high',fs=sample_rate_val); audio_filt_plot=sp_signal.filtfilt(b_hp,a_hp,marked_audio); rng_plot=np.random.default_rng(key_val); correlations=[]
    for i in range(nbits):
        pn=rng_plot.choice([-1.0,1.0],size=chip_len)
        pn_f=sp_signal.filtfilt(b_hp,a_hp,pn)
        seg=audio_filt_plot[i*chip_len:(i+1)*chip_len]
        correlations.append(np.dot(seg,pn_f)/chip_len)
    bit_indices=np.arange(1,nbits+1); bar_colors=['#27AE60' if b==1 else '#8E44AD' for b in bits]
    ax_c.bar(bit_indices,correlations,color=bar_colors,width=0.6,edgecolor='#2C3E50',lw=0.8); ax_c.axhline(0.0,color='black',lw=1.0,ls='-')
    ax_c.set_xlabel('Порядковый номер бита полезной нагрузки'); ax_c.set_ylabel('Нормированная корреляция'); ax_c.set_title('Корреляционный отклик согласованного детектора при слепом декодировании')
    ax_c.grid(True); plt.tight_layout(); plt.savefig(fig_dir/"audio_watermark_analysis.png", dpi=300); plt.savefig(fig_dir/"audio_wave.png", dpi=300); plt.close()
    snr_levels,audio_snr_bers=[i for i in range(30,-1,-5)],[]
    for s_target in snr_levels:
        att_a=attack_awgn(marked_audio,snr_db=s_target,seed=99)
        dec_a=DecodeAudioDSSS(att_a,nbits,chip_len=chip_len,seed=key_val,sample_rate=sample_rate_val)
        audio_snr_bers.append(calc_ber(bits, dec_a))
    cutoff_levels,audio_lp_bers=[16000,12000,8000,6000,4000,3000,2000],[]
    for fc in cutoff_levels:
        att_a=attack_lowpass(marked_audio,sample_rate=sample_rate_val,cutoff_hz=fc)
        dec_a=DecodeAudioDSSS(att_a,nbits,chip_len=chip_len,seed=key_val,sample_rate=sample_rate_val)
        audio_lp_bers.append(calc_ber(bits,dec_a))
    fig,(ax_a1,ax_a2)=plt.subplots(1,2,figsize=(11, 4.8),dpi=300)
    ax_a1.plot(snr_levels, audio_snr_bers, marker='o', color='#27AE60', lw=2, label='Битовая ошибка (BER)')
    ax_a1.set_xlabel('Отношение сигнал/шум канала (SNR, дБ)'); ax_a1.set_ylabel('Коэффициент ошибок BER'); ax_a1.set_title('Устойчивость аудио к аддитивному шуму'); ax_a1.set_ylim(-0.02,0.45); ax_a1.grid(True); ax_a1.legend()
    ax_a2.plot(cutoff_levels, audio_lp_bers, marker='^', color='#8E44AD', lw=2, label='Битовая ошибка (BER)'); ax_a2.set_xlabel('Частота среза ФНЧ (Гц)'); ax_a2.set_ylabel('Коэффициент ошибок BER')
    ax_a2.set_title('Устойчивость аудио к фильтрации'); ax_a2.set_ylim(-0.02,0.45); ax_a2.grid(True); ax_a2.legend(); plt.tight_layout(); plt.savefig(fig_dir/"audio_robustness_curves.png", dpi=300); plt.close()
    np.savez(results_dir/"image_case.npz",host=np.asarray(host_img),marked=np.asarray(marked_img),payload=bits,decoded_clean=dec_bits_clean,psnr_clean=psnr_clean,
             jpeg_qualities=np.array(jpeg_qualities),jpeg_bers=np.array(jpeg_bers),noise_sigmas=np.array(noise_sigmas),noise_bers=np.array(noise_bers),ssim_clean=ssim_clean)
    np.savez(results_dir/"audio_case.npz",host=host_audio,marked=marked_audio,payload=bits,decoded_clean=dec_audio_clean,snr_levels=np.array(snr_levels),
             audio_snr_bers=np.array(audio_snr_bers),cutoff_levels=np.array(cutoff_levels),audio_lp_bers=np.array(audio_lp_bers),snr_clean=snr_clean)
    print("\nЭксперименты успешно завершены! Все графики и результаты сохранены.")
if __name__=="__main__": main()

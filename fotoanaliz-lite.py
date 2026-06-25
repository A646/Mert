import cv2
import tkinter as tk
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import time

# dostum sozlugumuz nasil olmus cok havaliyim dimi ;)
TURKCE_SINIFLAR = {
    0: 'insan ( bu sensin :) )', 1: 'bisiklet', 2: 'araba', 3: 'motosiklet', 4: 'ucak',
    5: 'otobus', 6: 'tren', 7: 'kamyon', 8: 'tekne', 9: 'trafik lambasi',
    10: 'yangin muslugu', 11: 'dur levhasi', 12: 'parkmetre', 13: 'bank',
    14: 'kus', 15: 'kedi', 16: 'kopek', 17: 'at', 18: 'koyun', 19: 'inek',
    20: 'fil', 21: 'ayi', 22: 'zebra', 23: 'zurafa', 24: 'sirt cantasi',
    25: 'semsiye', 26: 'el cantasi', 27: 'suitup barney stinson', 28: 'bavul', 29: 'frizbi',
    30: 'kayak', 31: 'snowboard', 32: 'spor topu', 33: 'ucurtma',
    34: 'beyzbol sopasi', 35: 'beyzbol eldiveni', 36: 'kaykay',
    37: 'sorf tahtasi', 38: 'tenis raketi', 39: 'sise', 40: 'sarap kadehi',
    41: 'fincan', 42: 'catal', 43: 'bicak', 44: 'kasik', 45: 'kase',
    46: 'muz', 47: 'elma', 48: 'sandvic', 49: 'Portakal', 50: 'fil necati seni ariyo',
    51: 'havuc', 52: 'sosisli sandvic', 53: 'pizza', 54: 'donut', 55: 'kek',
    56: 'sandalye', 57: 'kanepe', 58: 'saksi bitkisi', 59: 'yatak',
    60: 'yemek masasi', 61: 'tuvalet', 62: 'televizyon', 63: 'emmiooglu(notebook)',
    64: 'fare', 65: 'uzaktan kumanda', 66: 'klavye', 67: 'cep telefonu',
    68: 'mikrodalga', 69: 'firin', 70: 'ekmek kizartma makinesi', 71: 'lavabo',
    72: 'buzdolabi', 73: 'kitap', 74: 'saat', 75: 'vazo', 76: 'makas',
    77: 'oyuncak ayi', 78: 'sac kurutma makinesi', 79: 'dis fircasi'
}

class NesneTanimaUI:
    def __init__(self, pencere):
        self.pencere = pencere
        self.pencere.title(" bu bilgisayar nesnelerin ne oldugunu biliyor. iste kaniti :)")
        self.pencere.geometry("800x700")
        self.pencere.protocol("WM_DELETE_WINDOW", self.kapat)

        # caktirma ben model kodunu burdan aldim rafikim
        print("sabrrını yidim model yukleniy az bekle <3 ")
        self.model = YOLO('yolov8n.pt') 

        #  ui icin yaptıgım bokluklar
        self.ust_frame = tk.Frame(self.pencere)
        self.ust_frame.pack(pady=15)

        tk.Label(self.ust_frame, text="Sadece bir nesne görmemi istiyorsan söyle:", font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
        self.arama_kutusu = tk.Entry(self.ust_frame, font=("Arial", 12), width=20)
        self.arama_kutusu.pack(side=tk.LEFT, padx=5)

        self.video_ekrani = tk.Label(self.pencere)
        self.video_ekrani.pack()

        # ısıklar dans ve kamera ;)
        self.kamera = cv2.VideoCapture(0)
        
        # geciktirici kod ;)
        self.input_frame = None  # kutucu cocuk kutucu cocuk ye beni kutucu cocuk
        self.output_boxes = []   # kargo kutusunun üstünde yazan boktan mesela makas var elimde makas yazıyor ekranda o kadar havalı ki ;)
        self.kapatma_flag = threading.Event() # tkinter kapanacak illaki kapanınca bu rastgele boktan tahminler dursun diye :(

        # bu sayı gösterme döngüsü
        self.tespit_thread = threading.Thread(target=self.yapay_zeka_dongusu, daemon=True)
        self.tespit_thread.start()

        # ve kamerada dunyaya geliyor yzmiz
        self.goruntu_guncelle()

    def yapay_zeka_dongusu(self):
        """ayrılalım necmi ayrılalım lutfen ayrılaım ben yapamıyorum ;)"""
        while not self.kapatma_flag.is_set():
            if self.input_frame is not None:
                # cozunurluk boka donmesi icin yazdıgım kumut cunku ben cok havaliyim :)
                sonuclar = self.model(self.input_frame, imgsz=640, verbose=False)
                # kutular hafız a efendiye gönderilsin ;)
                self.output_boxes = sonuclar[0].boxes
                
                # YZ kardeş sakin ol bizim alan dar sen acı az nefes al ya 
                time.sleep(0.01) # işlemci:ohh cok iyisin cok babapirosun rahatladım :)

    def goruntu_guncelle(self):
        """tost makinesinde bile kamera duzgun framelenmesi icin :)"""
        ret, kare = self.kamera.read()
        if ret:
            kare = cv2.flip(kare, 1)
            # geciktiriciye ver elde ettigin kadim bilgileri
            self.input_frame = kare.copy()

            aranan_kelime = self.arama_kutusu.get().strip().lower()

            # geciktirici yan etkileri
            #  siktiret yan etkiyi metkiyi video akıcı ise gerisi çocuk dassagı
            current_boxes = self.output_boxes # baskasının siki dassagını görme

            for kutu in current_boxes:
                x1, y1, x2, y2 = map(int, kutu.xyxy[0])
                sinif_id = int(kutu.cls[0])
                olasilik = float(kutu.conf[0])

                nesne_adi = TURKCE_SINIFLAR.get(sinif_id, "Bilinmeyen")

                if aranan_kelime and aranan_kelime not in nesne_adi:
                    continue

                # kutuma kutu kutuma kutu kutuma kutu sokarım kutuna 
                cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 255, 0), 2)
                etiket = f"{nesne_adi} (%{olasilik*100:.1f})"
                cv2.putText(kare, etiket, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # ui neden var tkinter sen neden direk olmuyorsun kardeşim neden bay anderson neden neden işe geç kalıyorsun 
            kare_rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            pil_resmi = Image.fromarray(kare_rgb)
            tk_resmi = ImageTk.PhotoImage(image=pil_resmi)
            
            self.video_ekrani.imgtk = tk_resmi
            self.video_ekrani.configure(image=tk_resmi)

        # göz yanılsaması çok havalı bişey sanki 30 hz yi 60 hzye çevirmiş kadar mutluyum çünkü öyleyim
        self.pencere.after(33, self.goruntu_guncelle)

    def kapat(self):
        # tkinter kapanırsan kapansın yaverlerin cavus kesilirse nası olsa yaverlere gerek yok
        self.kapatma_flag.set()
        if self.tespit_thread.is_alive():
            self.tespit_thread.join() # yaverlerin infazını bekle
        self.kamera.release()
        self.pencere.destroy()

# mainimi kızlara vermedim ama sana vercem @malrobot ;) (oh son komut son arzu son haz o son umut ve mavi hayallerimiz bitti sıra siyah geceye geldi)
# yoldaşım buraya kadar gelmen benim için büyük bir onur valla githubda çoğu sadece indiriyor ama kodlara bakmıyor belki oral vibral enfeksiyon koydum neyse sen iyi adamsın kodun içine bakmak ayrı adamlık bakmamak ayrı madamlık ;(
if __name__ == "__main__":
    pencere = tk.Tk()
    uygulama = NesneTanimaUI(pencere)
    pencere.mainloop()
import cv2
import mediapipe as mp

# 1. Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,  # Deteksi 1 tangan utama
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

# 2. Buka Webcam (0 biasanya adalah kamera bawaan)
cap = cv2.VideoCapture(0)

while cap.isOpened():
  success, frame = cap.read()
  if not success:
    print('Kamera tidak terdeteksi.')
    break

  # Mirror tampilan kamera agar pergerakan terasa alami
  frame = cv2.flip(frame, 1)

  # Konversi warna BGR ke RGB (karena MediaPipe menggunakan RGB)
  frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  results = hands.process(frame_rgb)

  is_two_fingers = False

  # 3. Deteksi Pose Jari Tangan
  if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
      # Gambar titik landmark di tangan (opsional)
      mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

      lm = hand_landmarks.landmark

      # Di OpenCV, sumbu Y semakin ke atas nilainya semakin KECIL.
      # Jari terbuka jika ujung jari (tip) posisi Y-nya lebih kecil dibanding sendi di bawahnya (pip).
      index_up = lm[8].y < lm[6].y  # Jari Telunjuk
      middle_up = lm[12].y < lm[10].y  # Jari Tengah
      ring_up = lm[16].y < lm[14].y  # Jari Manis
      pinky_up = lm[20].y < lm[18].y  # Jari Kelingking

      # Kondisi 2 jari (Telunjuk & Tengah NAIK, Manis & Kelingking TURUN)
      if index_up and middle_up and not ring_up and not pinky_up:
        is_two_fingers = True

  # 4. Terapkan Efek Blur jika 2 Jari Terdeteksi
  if is_two_fingers:
    # cv2.GaussianBlur(sumber, (ukuran_kernel), sigmaX)
    # Ukuran kernel harus berupa bilangan ganjil positif (semakin besar = semakin blur)
    frame = cv2.GaussianBlur(frame, (99, 99), 30)

    # Menambahkan teks petunjuk di layar
    cv2.putText(
        frame,
        '',
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )

  # 5. Tampilkan Output Kamera
  cv2.imshow('Gesture Camera Blur', frame)

  # Tekan tombol 'q' di keyboard untuk keluar dari program
  if cv2.waitKey(1) & 0xFF == ord('q'):
    break

# Bersihkan resources
cap.release()
cv2.destroyAllWindows()
import sys
import cv2
import numpy as np
import pupil_labs.neon_recording as nr

RECORDING_DIR = r"19nov_video_2"
OUTPUT_VIDEO_PATH = "video_191126_exterior_2.mp4"


def draw_gaze_circle(img: np.ndarray, x: int, y: int, radius: int = 15, alpha: float = 0.40):
    #Dibuja un círculo con relleno verde translúcido y borde rojo sólido.
    h, w = img.shape[:2]

    # Límites recortados de la región de interés (ROI) para evitar desbordamientos en bordes
    x1 = max(0, x - radius)
    y1 = max(0, y - radius)
    x2 = min(w, x + radius + 1)
    y2 = min(h, y + radius + 1)

    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]

        # Máscara circular en coordenadas locales de la ROI
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x - x1, y - y1), radius, 255, -1)

        # Mezcla alfa en BGR: verde puro (0, 255, 0)
        green_fill = np.full_like(roi, (0, 255, 0), dtype=np.uint8)
        blended = cv2.addWeighted(green_fill, alpha, roi, 1.0 - alpha, 0)

        # Aplicar el relleno translúcido únicamente dentro del área circular
        roi[mask == 255] = blended[mask == 255]

    # Borde rojo sólido en BGR: (0, 0, 255)
    cv2.circle(img, (x, y), radius, (0, 0, 255), 2, lineType=cv2.LINE_AA)


def render_native_neon_recording(recording_path, output_path):
    print("Cargando grabación...")
    recording = nr.open(recording_path)

    # 1. Muestreo masivo del stream de mirada usando el array de timestamps del vídeo de escena
    print("Alineando timestamps de gaze y vídeo.")
    gaze_samples = recording.gaze.sample(recording.scene.time)

    fps = 30.0
    first_frame = recording.scene[0]
    height, width = first_frame.bgr.shape[:2]
    total_frames = len(recording.scene)

    # Detecta el video en la carpeta
    print(f"Vídeo detectado: {width}x{height} con {total_frames} frames en la escena.")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("Superponiendo gaze point.")
    # 2. Iteración en paralelo del fotograma de vídeo y su muestra de mirada correspondiente
    for frame_idx, (scene_frame, gaze_datum) in enumerate(zip(recording.scene, gaze_samples)):
        img = scene_frame.bgr.copy()

        # Extraer las coordenadas del atributo 'point'
        if gaze_datum is not None and hasattr(gaze_datum, 'point') and gaze_datum.point is not None:
            gaze_x, gaze_y = gaze_datum.point[0], gaze_datum.point[1]

            if not np.isnan(gaze_x) and not np.isnan(gaze_y):
                x = int(gaze_x)
                y = int(gaze_y)

                if 0 <= x < width and 0 <= y < height:
                    draw_gaze_circle(img, x, y, radius=15, alpha=0.40)

        out.write(img)

        if frame_idx % 100 == 0:
            print(f"{frame_idx}/{total_frames} frames procesados.", end='\r')

    out.release()
    cv2.destroyAllWindows()
    print(f"\nVídeo generado con éxito en: {output_path}")


if __name__ == "__main__":
    render_native_neon_recording(RECORDING_DIR, OUTPUT_VIDEO_PATH)
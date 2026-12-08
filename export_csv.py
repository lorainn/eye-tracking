import pupil_labs.neon_recording as nr
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

recording_path = Path("9nov_prueba_plato")
export_path = recording_path / "csv"
export_path.mkdir(parents=True, exist_ok=True)

recording = nr.open(recording_path)

# exportar Gaze
try:
    print("Exportando gaze.csv...")
    gaze_times = recording.gaze.time
    
    # Muestreamos el estado worn basándonos en los timestamps de la mirada
    worn_values = None
    if hasattr(recording, 'worn'):
        raw_worn = recording.worn.sample(gaze_times).worn
        # Convertimos los valores 255/0 a booleanos True/False
        worn_values = np.array(raw_worn) == 255

    gaze_df = pd.DataFrame({
        "timestamp_ns": gaze_times,
        "gaze_x": recording.gaze.point[:, 0],
        "gaze_y": recording.gaze.point[:, 1],
        "worn": worn_values,
    })
    gaze_df.to_csv(export_path / "gaze.csv", index=False)
except Exception as e:
    print(f"Error exportando gaze: {e}")

# exportar Fixations
try:
    if hasattr(recording, 'fixations') and len(recording.fixations) > 0:
        print("Exportando fixations.csv...")
        fix = recording.fixations
        fix_df = pd.DataFrame({
            "start_timestamp_ns": fix.start_time,
            "end_timestamp_ns": fix.stop_time,
            "duration_ms": (fix.stop_time - fix.start_time) / 1e6,
            "mean_x": fix.mean_gaze_point[:, 0],
            "mean_y": fix.mean_gaze_point[:, 1],
        })
        fix_df.to_csv(export_path / "fixations.csv", index=False)
except Exception as e:
    print(f"Error exportando fixations: {e}")
    
# exportar blinks.csv
try:
    if hasattr(recording, 'blinks') and recording.blinks is not None:
        print("Exportando blinks.csv...")
        blk = recording.blinks
        blinks_df = pd.DataFrame({
            "start_timestamp_ns": blk.start_time,
            "end_timestamp_ns": blk.stop_time,
            "duration_ms": (blk.stop_time - blk.start_time) / 1e6,
        })
        blinks_df.to_csv(export_path / "blinks.csv", index=False)
except Exception as e:
    print(f"Error exportando blinks.csv: {e}")
    
# exportar saccades.csv
try:
    if hasattr(recording, 'saccades') and recording.saccades is not None:
        print("Exportando saccades.csv...")
        sac = recording.saccades
        saccades_df = pd.DataFrame({
            "start_timestamp_ns": sac.start_time,
            "end_timestamp_ns": sac.stop_time,
            "duration_ms": (sac.stop_time - sac.start_time) / 1e6,
            "amplitude_px": sac.amplitude,
            "mean_velocity_px_s": sac.mean_velocity,
            "peak_velocity_px_s": sac.max_velocity,
        })
        if hasattr(sac, "amplitude_deg"):
                saccades_df["amplitude_deg"] = sac.amplitude_deg
        saccades_df.to_csv(export_path / "saccades.csv", index=False)
except Exception as e:
    print(f"Error exportando saccades.csv: {e}")

# exportar diámetros de pupila e información del estado del ojo
try:
    if hasattr(recording, 'pupil') and recording.pupil is not None:
        print("Exportando pupil_data.csv...")
        pupil = recording.pupil
        eyeball = recording.eyeball if hasattr(recording, 'eyeball') else None
        
        eye_dict = {
            "timestamp_ns": pupil.time,
            "pupil_diameter_left_mm": pupil.diameter_left,
            "pupil_diameter_right_mm": pupil.diameter_right,
        }
        if eyeball is not None:
            print("Agregando datos del globo ocular...")
            if eyeball.center_left is not None:
                eye_dict["eyeball_center_left_x"] = eyeball.center_left[:, 0]
                eye_dict["eyeball_center_left_y"] = eyeball.center_left[:, 1]
                eye_dict["eyeball_center_left_z"] = eyeball.center_left[:, 2]
            if eyeball.center_right is not None:
                eye_dict["eyeball_center_right_x"] = eyeball.center_right[:, 0]
                eye_dict["eyeball_center_right_y"] = eyeball.center_right[:, 1]
                eye_dict["eyeball_center_right_z"] = eyeball.center_right[:, 2]
            if hasattr(eyeball, "optical_axis_left") and eyeball.optical_axis_left is not None:
                    eye_dict["optical_axis_left_x"] = eyeball.optical_axis_left[:, 0]
                    eye_dict["optical_axis_left_y"] = eyeball.optical_axis_left[:, 1]
                    eye_dict["optical_axis_left_z"] = eyeball.optical_axis_left[:, 2]
            if hasattr(eyeball, "optical_axis_right") and eyeball.optical_axis_right is not None:
                eye_dict["optical_axis_right_x"] = eyeball.optical_axis_right[:, 0]
                eye_dict["optical_axis_right_y"] = eyeball.optical_axis_right[:, 1]
                eye_dict["optical_axis_right_z"] = eyeball.optical_axis_right[:, 2]
        
        if hasattr(recording, "eyelid") and recording.eyelid is not None:
                print("Agregando datos del párpado...")
                eyelid = recording.eyelid
                if hasattr(eyelid, "angle_left") and eyelid.angle_left is not None:
                    eye_dict["eyelid_angle_top_left_rad"] = eyelid.angle_left[:, 0]
                    eye_dict["eyelid_angle_bottom_left_rad"] = eyelid.angle_left[:, 1]
                if hasattr(eyelid, "aperture_left") and eyelid.aperture_left is not None:
                    eye_dict["eyelid_aperture_left_mm"] = eyelid.aperture_left
                if hasattr(eyelid, "angle_right") and eyelid.angle_right is not None:
                    eye_dict["eyelid_angle_top_right_rad"] = eyelid.angle_right[:, 0]
                    eye_dict["eyelid_angle_bottom_right_rad"] = eyelid.angle_right[:, 1]
                if hasattr(eyelid, "aperture_right") and eyelid.aperture_right is not None:
                    eye_dict["eyelid_aperture_right_mm"] = eyelid.aperture_right
         
        pd.DataFrame(eye_dict).to_csv(export_path / "pupil_data.csv", index=False)
except Exception as e:
    print(f"Error exportando pupila: {e}")

try:
    if hasattr(recording, 'imu') and len(recording.imu) > 0:
        print("Exportando imu.csv...")
        imu = recording.imu
        
        imu_dict = {
            "timestamp_ns": imu.time,
            "gyro_x_deg_s": imu.angular_velocity[:, 0],
            "gyro_y_deg_s": imu.angular_velocity[:, 1],
            "gyro_z_deg_s": imu.angular_velocity[:, 2],
            "accel_x_g": imu.acceleration[:, 0],
            "accel_y_g": imu.acceleration[:, 1],
            "accel_z_g": imu.acceleration[:, 2],
        }
        
        if hasattr(imu, 'rotation') and imu.rotation is not None:
            # imu.rotation viene en orden [x, y, z, w]
            eulers = Rotation.from_quat(imu.rotation).as_euler(seq="yxz", degrees=True)
            imu_dict["roll_deg"] = eulers[:, 1]
            imu_dict["pitch_deg"] = eulers[:, 0]
            imu_dict["yaw_deg"] = eulers[:, 2]
            imu_dict["quaternion_x"] = imu.rotation[:, 0]
            imu_dict["quaternion_y"] = imu.rotation[:, 1]
            imu_dict["quaternion_z"] = imu.rotation[:, 2]
            imu_dict["quaternion_w"] = imu.rotation[:, 3]
            
        pd.DataFrame(imu_dict).to_csv(export_path / "imu.csv", index=False)
except Exception as e:
    print(f"Error exportando IMU: {e}")
    
print(f"\nExportación completada en: {export_path.resolve()}")

########################################################################
#
# Copyright (c) 2022, STEREOLABS.
#
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
########################################################################

import sys
import pyzed.sl as sl
import numpy as np
import cv2
from pathlib import Path
import enum
import argparse
import os 
import pickle
class AppType(enum.Enum):
    LEFT_AND_RIGHT = 1
    LEFT_AND_DEPTH = 2
    LEFT_AND_DEPTH_16 = 3


def build_preprocess_cfg(width, height, cam_mat, opt):
    """Build resize/crop config and updated intrinsics."""
    cfg = {
        "enabled": False,
        "do_resize": False,
        "do_crop": False,
        "resize_width": int(width),
        "resize_height": int(height),
        "crop_x0": 0,
        "crop_y0": 0,
        "crop_x1": int(width),
        "crop_y1": int(height),
        "out_width": int(width),
        "out_height": int(height),
        "cam_mat_out": np.array(cam_mat, dtype=np.float32).copy(),
    }

    K = np.array(cam_mat, dtype=np.float32).copy()
    cur_w, cur_h = int(width), int(height)

    # Resize first.
    if opt.resize_width > 0 and opt.resize_height > 0:
        # If resize value <= 1, treat it as a scale ratio; otherwise as absolute pixels.
        if opt.resize_width <= 1.0:
            resize_w = max(1, int(round(float(cur_w) * float(opt.resize_width))))
        else:
            resize_w = max(1, int(round(float(opt.resize_width))))

        if opt.resize_height <= 1.0:
            resize_h = max(1, int(round(float(cur_h) * float(opt.resize_height))))
        else:
            resize_h = max(1, int(round(float(opt.resize_height))))

        sx = float(resize_w) / float(cur_w)
        sy = float(resize_h) / float(cur_h)
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] *= sx
        K[1, 2] *= sy
        cur_w, cur_h = resize_w, resize_h
        cfg["do_resize"] = True
        cfg["resize_width"] = cur_w
        cfg["resize_height"] = cur_h

    # Crop after resize.
    crop_w = int(opt.crop_width)
    crop_h = int(opt.crop_height)
    if opt.crop_size > 0:
        if crop_w <= 0:
            crop_w = int(opt.crop_size)
        if crop_h <= 0:
            crop_h = int(opt.crop_size)

    if crop_w > 0 and crop_h > 0:
        if crop_w > cur_w or crop_h > cur_h:
            raise ValueError(
                f"Crop size ({crop_w}x{crop_h}) exceeds image size ({cur_w}x{cur_h})"
            )

        if opt.crop_mode == "principal":
            center_x = float(K[0, 2])
            center_y = float(K[1, 2])
        else:
            center_x = 0.5 * float(cur_w)
            center_y = 0.5 * float(cur_h)

        x0 = int(round(center_x - crop_w / 2.0))
        y0 = int(round(center_y - crop_h / 2.0))
        x0 = max(0, min(x0, cur_w - crop_w))
        y0 = max(0, min(y0, cur_h - crop_h))
        x1 = x0 + crop_w
        y1 = y0 + crop_h

        K[0, 2] -= float(x0)
        K[1, 2] -= float(y0)

        cfg["do_crop"] = True
        cfg["crop_x0"] = x0
        cfg["crop_y0"] = y0
        cfg["crop_x1"] = x1
        cfg["crop_y1"] = y1
        cur_w, cur_h = crop_w, crop_h

    cfg["enabled"] = cfg["do_resize"] or cfg["do_crop"]
    cfg["out_width"] = int(cur_w)
    cfg["out_height"] = int(cur_h)
    cfg["cam_mat_out"] = K
    return cfg


def apply_preprocess_color(image, cfg):
    out = image
    if cfg["do_resize"]:
        out = cv2.resize(out, (cfg["resize_width"], cfg["resize_height"]), interpolation=cv2.INTER_LINEAR)
    if cfg["do_crop"]:
        out = out[cfg["crop_y0"]:cfg["crop_y1"], cfg["crop_x0"]:cfg["crop_x1"]]
    return out


def apply_preprocess_depth(depth, cfg):
    out = depth
    if cfg["do_resize"]:
        out = cv2.resize(out, (cfg["resize_width"], cfg["resize_height"]), interpolation=cv2.INTER_NEAREST)
    if cfg["do_crop"]:
        out = out[cfg["crop_y0"]:cfg["crop_y1"], cfg["crop_x0"]:cfg["crop_x1"]]
    return out


def progress_bar(percent_done, bar_length=50):
    #Display a progress bar
    done_length = int(bar_length * percent_done / 100)
    bar = '=' * done_length + '-' * (bar_length - done_length)
    sys.stdout.write('[%s] %i%s\r' % (bar, percent_done, '%'))
    sys.stdout.flush()

def save_depth(depth, filename):
    depth = np.nan_to_num(depth, nan=0.0)
    depth[depth > 8.0] = 0
    # Set depth to 0 if NaN
    depth_scaled = (depth / opt.depth_scale).astype(np.uint16)
    depth_lsb = np.bitwise_and(depth_scaled, 0xFF)  # Least significant byte
    depth_msb = np.right_shift(depth_scaled, 8)  # Most significant byte
    depth_encoded = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
    depth_encoded[..., 2] = depth_lsb
    depth_encoded[..., 1] = depth_msb

    cv2.imwrite(filename, depth_encoded)

def save_meta(calib_data, filename):
    with open(filename, 'wb') as f:
        pickle.dump(calib_data, f)
    
def main():
    # Get input parameters
    svo_input_path = opt.input_svo_file
    output_dir = opt.output_path_dir
    avi_output_path = opt.output_avi_file 
    output_as_video = True    
    app_type = AppType.LEFT_AND_RIGHT
    if opt.mode == 1 or opt.mode == 3:
        app_type = AppType.LEFT_AND_DEPTH
    if opt.mode == 4:
        app_type = AppType.LEFT_AND_DEPTH_16
    
    # Check if exporting to AVI or SEQUENCE
    if opt.mode !=0 and opt.mode !=1:
        output_as_video = False

    if not output_as_video and not os.path.isdir(output_dir):
        sys.stdout.write("Input directory doesn't exist. Check permissions or create it.\n",
                         output_dir, "\n")
        exit()
    print(f"input_svo_file: {svo_input_path}")
    print(f"output_dir: {output_dir}")
    # Specify SVO path parameter
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(svo_input_path)
    init_params.svo_real_time_mode = False  # Don't convert in realtime
    init_params.coordinate_units = sl.UNIT.METER  # Use milliliter units (for depth measurements)

    # Create ZED objects
    zed = sl.Camera()

    # Open the SVO file specified as a parameter
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.stdout.write(repr(err))
        zed.close()
        exit()
    
   # Get camera information
    camera_info = zed.get_camera_information()
    
    calibration_params = camera_info.camera_configuration.calibration_parameters
    # print(f"left: fx {calibration_params.left_cam.fx} fy {calibration_params.left_cam.fy} cx {calibration_params.left_cam.cx} cy {calibration_params.left_cam.cy}")
    # print(f"right: fx {calibration_params.right_cam.fx} fy {calibration_params.right_cam.fy} cx {calibration_params.right_cam.cx} cy {calibration_params.right_cam.cy}")
    # print(f"baseline: {calibration_params.get_camera_baseline()}")

    left_cam_mat = np.array([
        [calibration_params.left_cam.fx, 0, calibration_params.left_cam.cx],
        [0, calibration_params.left_cam.fy, calibration_params.left_cam.cy],
        [0, 0, 1]
    ])
    # Create dictionary with camera matrix and other parameters if needed
    calib_data = {
        'camMat': left_cam_mat,
        'stereo_camMat': left_cam_mat,
        'stereo_baseline': calibration_params.get_camera_baseline()
    }
    # Get image size
    image_size = zed.get_camera_information().camera_configuration.resolution
    width = image_size.width
    height = image_size.height
    preprocess_cfg = build_preprocess_cfg(width, height, left_cam_mat, opt)
    out_width = preprocess_cfg["out_width"]
    out_height = preprocess_cfg["out_height"]
    width_sbs = out_width * 2
    calib_data['camMat'] = preprocess_cfg["cam_mat_out"].copy()
    calib_data['stereo_camMat'] = preprocess_cfg["cam_mat_out"].copy()

    if preprocess_cfg["enabled"]:
        print(
            f"preprocess enabled: {width}x{height} -> {out_width}x{out_height}, "
            f"resize={preprocess_cfg['do_resize']}, crop={preprocess_cfg['do_crop']}"
        )
    
    # Prepare side by side image container equivalent to CV_8UC4
    svo_image_sbs_rgba = np.zeros((out_height, width_sbs, 4), dtype=np.uint8)

    # Prepare single image containers
    left_image = sl.Mat()
    right_image = sl.Mat()
    depth_image = sl.Mat()

    video_writer = None
    if output_as_video:
        # Create video writer with MPEG-4 part 2 codec
        video_writer = cv2.VideoWriter(avi_output_path,
                                       cv2.VideoWriter_fourcc('M', '4', 'S', '2'),
                                       max(zed.get_camera_information().camera_configuration.fps, 25),
                                       (width_sbs, out_height))
        if not video_writer.isOpened():
            sys.stdout.write("OpenCV video writer cannot be opened. Please check the .avi file path and write "
                             "permissions.\n")
            zed.close()
            exit()
    
    rt_param = sl.RuntimeParameters()

    # Start SVO conversion to AVI/SEQUENCE
    sys.stdout.write("Converting SVO... Use Ctrl-C to interrupt conversion.\n")

    nb_frames = zed.get_svo_number_of_frames()

    while True:
        err = zed.grab(rt_param)
        if err == sl.ERROR_CODE.SUCCESS:
            svo_position = zed.get_svo_position()
            if svo_position % opt.interval != 0:
                continue
            svo_save_position = int(svo_position / opt.interval)

            # Retrieve SVO images
            zed.retrieve_image(left_image, sl.VIEW.LEFT)

            if app_type == AppType.LEFT_AND_RIGHT:
                zed.retrieve_image(right_image, sl.VIEW.RIGHT)
            elif app_type == AppType.LEFT_AND_DEPTH:
                zed.retrieve_image(right_image, sl.VIEW.DEPTH)
            elif app_type == AppType.LEFT_AND_DEPTH_16:
                zed.retrieve_measure(depth_image, sl.MEASURE.DEPTH)

            zed.retrieve_measure(depth_image, sl.MEASURE.DEPTH)

            left_np = apply_preprocess_color(left_image.get_data(), preprocess_cfg)
            right_np = None
            if app_type != AppType.LEFT_AND_DEPTH_16:
                right_np = apply_preprocess_color(right_image.get_data(), preprocess_cfg)
            depth_np = apply_preprocess_depth(depth_image.get_data(), preprocess_cfg)

            if output_as_video:
                # Copy the left image to the left side of SBS image
                svo_image_sbs_rgba[:, 0:out_width, :] = left_np

                # Copy the right image to the right side of SBS image
                svo_image_sbs_rgba[:, out_width:, :] = right_np

                # Convert SVO image from RGBA to RGB
                ocv_image_sbs_rgb = cv2.cvtColor(svo_image_sbs_rgba, cv2.COLOR_RGBA2RGB)

                # Write the RGB image in the video
                video_writer.write(ocv_image_sbs_rgb)
            else:
                # Generate file names
                rgb_filename = output_dir +"/rgb/"+ ("%s.jpg" % str(svo_save_position).zfill(4))
                left_filename = output_dir +"/ir/"+ ("%s_left.png" % str(svo_save_position).zfill(4))
                right_filename = output_dir +"/ir/"+ ("%s_right.png" if app_type == AppType.LEFT_AND_RIGHT
                                           else "%s_depth.png") % str(svo_save_position).zfill(4)
                depth_filename = output_dir +"/depth_ZED/"+ ("%s.png" % str(svo_save_position).zfill(4))
                meta_filename = output_dir +"/meta/"+ ("%s.pkl" % str(svo_save_position).zfill(4))
                
                os.makedirs(output_dir +"/ir", exist_ok=True)
                os.makedirs(output_dir +"/depth_ZED", exist_ok=True)
                os.makedirs(output_dir +"/meta", exist_ok=True)
                os.makedirs(output_dir +"/rgb", exist_ok=True)
                # Save Left images
                cv2.imwrite(str(left_filename), left_np)
                cv2.imwrite(str(rgb_filename), left_np)

                if app_type != AppType.LEFT_AND_DEPTH_16:
                    # Save right images
                    cv2.imwrite(str(right_filename), right_np)
                save_depth(depth_np, depth_filename)
                save_meta(calib_data, meta_filename)

            # Display progress
            progress_bar((svo_position + 1) / nb_frames * 100, 30)
        if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            progress_bar(100 , 30)
            sys.stdout.write("\nSVO end has been reached. Exiting now.\n")
            break
    if output_as_video:
        # Close the video writer
        video_writer.release()

    zed.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--mode', type = int, required=True, help= " Mode 0 is to export LEFT+RIGHT AVI. \n Mode 1 is to export LEFT+DEPTH_VIEW Avi. \n Mode 2 is to export LEFT+RIGHT image sequence. \n Mode 3 is to export LEFT+DEPTH_View image sequence. \n Mode 4 is to export LEFT+DEPTH_16BIT image sequence.")
    parser.add_argument('--input_svo_file', type=str, required=True, help='Path to the .svo file')
    parser.add_argument('--output_avi_file', type=str, help='Path to the output .avi file, if mode includes a .avi export', default = '')
    parser.add_argument('--output_path_dir', type = str, help = 'Path to a directory, where .png will be written, if mode includes image sequence export', default = '')
    parser.add_argument('--interval', type = int, help = 'Interval of frames to save', default = 1)
    parser.add_argument('--depth_scale', type = float, help = 'Depth scale', default = 0.00012498664727900177)
    parser.add_argument('--resize_width', type=float, default=-1,
                        help='Optional resize width before export. <=1 means width scale ratio, >1 means target pixels.')
    parser.add_argument('--resize_height', type=float, default=-1,
                        help='Optional resize height before export. <=1 means height scale ratio, >1 means target pixels.')
    parser.add_argument('--crop_size', type=int, default=-1, help='Optional square crop size after resize')
    parser.add_argument('--crop_width', type=int, default=-1, help='Optional crop width after resize')
    parser.add_argument('--crop_height', type=int, default=-1, help='Optional crop height after resize')
    parser.add_argument('--crop_mode', type=str, default='principal', choices=['principal', 'center'],
                        help='Crop anchor mode: principal point or image center')
    opt = parser.parse_args()
    os.makedirs(opt.output_path_dir, exist_ok=True)
    if (opt.resize_width > 0) != (opt.resize_height > 0):
        print("Please provide both --resize_width and --resize_height, or neither.")
        exit()
    if opt.crop_size <= 0 and ((opt.crop_width > 0) != (opt.crop_height > 0)):
        print("Please provide both --crop_width and --crop_height when --crop_size is not used.")
        exit()
    if opt.mode > 4 or opt.mode < 0 :
        print("Mode shoud be between 0 and 4 included. \n Mode 0 is to export LEFT+RIGHT AVI. \n Mode 1 is to export LEFT+DEPTH_VIEW Avi. \n Mode 2 is to export LEFT+RIGHT image sequence. \n Mode 3 is to export LEFT+DEPTH_View image sequence. \n Mode 4 is to export LEFT+DEPTH_16BIT image sequence.")
        exit()
    if not opt.input_svo_file.endswith(".svo") and not opt.input_svo_file.endswith(".svo2"): 
        print("--input_svo_file parameter should be a .svo file but is not : ",opt.input_svo_file,"Exit program.")
        exit()
    if not os.path.isfile(opt.input_svo_file):
        print("--input_svo_file parameter should be an existing file but is not : ",opt.input_svo_file,"Exit program.")
        exit()
    if opt.mode < 2 and len(opt.output_avi_file)==0:
        print("In mode ",opt.mode,", output_avi_file parameter needs to be specified.")
        exit()
    if opt.mode < 2 and not opt.output_avi_file.endswith(".avi"):
        print("--output_avi_file parameter should be a .avi file but is not : ",opt.output_avi_file,"Exit program.")
        exit()
    if opt.mode >=2  and len(opt.output_path_dir)==0 :
        print("In mode ",opt.mode,", output_path_dir parameter needs to be specified.")
        exit()
    if opt.mode >=2 and not os.path.isdir(opt.output_path_dir):
        print("--output_path_dir parameter should be an existing folder but is not : ",opt.output_path_dir,"Exit program.")
        exit()
    main()

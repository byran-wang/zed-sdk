## save only one left_image.png, right_image.png and depth_image.png
# cd '/home/simba/Documents/project/zed-sdk/depth sensing/depth sensing/cpp/build' && make -j && ./ZED_Depth_Sensing

eval "$(conda shell.bash hook)"
conda activate py38cu116_GS_ICP

dataset_dir=/home/simba/Documents/dataset/WonderHOI/ZED
scene_name=air_gun
# iterate over all scenes in the dataset directory
for scene_name in $(ls ${dataset_dir}); do
    cd /home/simba/Documents/project/zed-sdk/recording/export/svo/python && \
        python svo_export.py --mode 2 \
        --input_svo_file  ${dataset_dir}/${scene_name}/${scene_name}.svo2 \
        --output_path_dir ${dataset_dir}/${scene_name}/
done

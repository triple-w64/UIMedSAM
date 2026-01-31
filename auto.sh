python pre_CT_MR.py 
    -img_path data/FLARE22Train/images 
    -img_name_suffix _0000.nii.gz 
    -gt_path data/FLARE22Train/labels 
    -gt_name_suffix .nii.gz 
    -output_path data 
    -num_workers 4 
    -modality CT 
    -anatomy Abd 
    -window_level 40 
    -window_width 400 
    --save_nii 

python npz_to_npy.py -npz_dir data/MedSAM_train  -npy_dir data/npy -num_workers 4

    python train_one_gpu.py 
    -data_root data/MedSAM_train 
    -pretrained_checkpoint lite_medsam.pth 
    -work_dir work_dir 
    -num_workers 4 
    -batch_size 4 
    -num_epochs 10
import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch
import torch.nn.functional as F
from ppd.utils.set_seed import set_seed
from ppd.models.ppd import PixelPerfectDepth
from ppd.utils.depth2pcd import depth2pcd
from ppd.utils.align_depth_func import recover_metric_depth_ransac

from ppd.moge.model.v2 import MoGeModel 

import open3d as o3d
import colmap_utils
import geometric_utility

def depth_visualization(image, depth, depth_range, mask, file_name):
    vis_depth = (depth - depth_range[0]) / (depth_range[1] - depth_range[0]) * 255.0
    vis_depth = vis_depth.astype(np.uint8)
    vis_depth = (cmap(vis_depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

    vis_mask = (mask * 255).astype(np.uint8)
    vis_mask = cv2.cvtColor(vis_mask, cv2.COLOR_GRAY2BGR)

    print(f"image.shape: {image.shape}, vis_depth.shape: {vis_depth.shape}, vis_mask.shape: {vis_mask.shape}")

    split_region = np.ones((image.shape[0], 50, 3), dtype=np.uint8) * 255
    combined_result = cv2.hconcat([cv2.cvtColor(image, cv2.COLOR_BGR2RGB), split_region, vis_depth, split_region, vis_mask])
    cv2.imwrite(file_name, combined_result)

def get_point_cloud(image, depth, mask, K, pose, file_name):
    pts3d, valid_mask = geometric_utility.depthmap_to_world_frame(depth, K, pose)
    valid_mask &= mask
    color = image[valid_mask]/255.0
    pts = pts3d[valid_mask]
    pcd_ppd = o3d.geometry.PointCloud()
    pcd_ppd.points = o3d.utility.Vector3dVector(pts)
    pcd_ppd.colors = o3d.utility.Vector3dVector(color)
    if args.apply_filter:
        cl, ind = pcd_ppd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
        pcd_ppd = pcd_ppd.select_by_index(ind)
    o3d.io.write_point_cloud(file_name, pcd_ppd)


def compute_point_cloud(ppd, moge, sfm, im_id, outdir):

    image_path = os.path.join(args.scene_folder, 'images', sfm.get_image_name(im_id))
    print( f"image_id: {im_id}, image_path: {image_path}")

    input_image = cv2.imread(image_path)
    depth, resized_image = ppd.infer_image(input_image)

    resize_H, resize_W = resized_image.shape[:2]
    resized_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)

    # depth = F.interpolate(depth, size=(H, W), mode='bilinear', align_corners=False)[0, 0]
    depth = depth.squeeze().cpu().numpy()

    depth_range = (depth[depth > 0].min(), depth[depth > 0].max())

    image_name = os.path.basename(image_path)

    # calibration from colmap
    K, pose, scale_x, scale_y = sfm.get_calibration_and_pose(im_id, resize_W, resize_H)

    #
    # raw depth from ppd
    #
    if True:
        get_point_cloud(resized_image, depth, depth > 0, K, pose, os.path.join(outdir, os.path.splitext(image_name)[0] + '_ppd.ply'))
        depth_visualization(resized_image, depth, depth_range, depth > 0, os.path.join(outdir, os.path.splitext(image_name)[0] + '_ppd.png'))

    #
    # registration with moge depth
    #
    # moge provide metric depth and intrinsic
    moge_image = torch.tensor(resized_image / 255, dtype=torch.float32, device=DEVICE).permute(2, 0, 1) 
    moge_depth, mask, intrinsic = moge.infer(moge_image)
    moge_depth[~mask] = moge_depth[mask].max()
    intrinsic[0, 0] *= resize_W 
    intrinsic[1, 1] *= resize_H
    intrinsic[0, 2] *= resize_W
    intrinsic[1, 2] *= resize_H

    print("intrinsic_moge: ", intrinsic)
    print("intrinsic_colmap: ", K)

    if True:
        get_point_cloud(resized_image, moge_depth, mask, K, pose, os.path.join(outdir, os.path.splitext(image_name)[0] + '_moge.ply'))
        depth_visualization(resized_image, moge_depth, depth_range, mask, os.path.join(outdir, os.path.splitext(image_name)[0] + '_moge.png'))


    # relative depth -> metric depth
    metric_depth = recover_metric_depth_ransac(depth, moge_depth, mask)
    if True:
        get_point_cloud(resized_image, metric_depth, mask, K, pose, os.path.join(outdir, os.path.splitext(image_name)[0] + '_metric.ply'))
        depth_visualization(resized_image, metric_depth, depth_range, mask, os.path.join(outdir, os.path.splitext(image_name)[0] + '_metric.png'))


if __name__ == '__main__':
    set_seed(666) # set random seed
    parser = argparse.ArgumentParser(description='Pixel-Perfect Depth')
    # parser.add_argument('--img_path', type=str, default='assets/examples')
    parser.add_argument('--scene_folder', '-sf', type=str, help='path to the scene folder', required=True)
    parser.add_argument('--image_id', '-i', type=int, help='image id')
    # parser.add_argument('--input_size', type=int, default=[1024, 768])
    parser.add_argument('--outdir', type=str, default='ppd_out')
    parser.add_argument('--semantics_pth', type=str, default='checkpoints/depth_anything_v2_vitl.pth')
    parser.add_argument('--sampling_steps', type=int, default=4)
    parser.add_argument('--pred_only', action='store_true', help='only display/save the predicted depth (no input image)')
    parser.add_argument('--save_npy', action='store_true', help='save raw depth prediction as .npy file (float32, unnormalized)')
    parser.add_argument('--apply_filter', action='store_false', default=True)

    args = parser.parse_args()

    outdir = os.path.join(args.scene_folder, args.outdir)

    sparse_folder = os.path.join(args.scene_folder, 'sparse')
    sfm = colmap_utils.ColmapReconstruction(sparse_folder)

    q_image_ids = []

    if args.image_id is not None:
        q_image_ids.append(args.image_id)
    else:
        q_image_ids = sfm.get_all_image_ids()

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

    moge = MoGeModel.from_pretrained("checkpoints/moge2.pt").to(DEVICE).eval()

    ppd = PixelPerfectDepth(semantics_pth=args.semantics_pth, sampling_steps=args.sampling_steps)
    ppd.load_state_dict(torch.load('checkpoints/ppd.pth', map_location='cpu'), strict=False)
    ppd = ppd.to(DEVICE).eval()

    os.makedirs(outdir, exist_ok=True)
    cmap = matplotlib.colormaps.get_cmap('Spectral')

    for k, im_id in enumerate(q_image_ids):
        print(f'Processing image {im_id}: {k+1}/{len(q_image_ids)}')
        compute_point_cloud(ppd, moge, sfm, im_id, outdir)



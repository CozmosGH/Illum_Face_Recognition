# Depth README

## What is in this repo?
- Script to plug into the [Depth Anything v2 repo](https://github.com/DepthAnything/Depth-Anything-V2) to get our depth dataset

## What is our depth data?
We use Depth Anything v2 to generate synthetic depth data on the RGB UMDFaces dataset  
Depth maps are computed with `--input-size 1024` for higher-resolution results (default is 518)  
Naming format: `{subdir number}_{image number}` + optional add-on + `.npy` / `.png`  

**Data types:**  
**.npy** → float32 depth data (depth maps), not normalized (this is the data we use in the project)  
**_depth16.png** → 16-bit visual depth map, normalized per image  
**.png** → colored depth RGB image (only for visualization), omitted for folder IDs > 700 due to excessive data size  

### Notes:
- Split into 3 .zip files due to the amount of data  
- Follows the same directory layout as UMDFaces  
- UMDFaces depth data subdirectories mirror the original image directory from UMDFaces  
- Data is stored in Google Drive  
- No lowlight nor augmented images were used as input  

<div align="center">

<table>
  <tr>
    <th align="center">Original RGB</th>
    <th align="center">Depth RGB (.png)</th>
    <th align="center">Depth16 (.png)</th>
  </tr>
  <tr>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/584cc41d-9f85-4770-89b6-1a4dd76268bb"
        alt="000003_rgb"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/b6df9c7c-0e98-4b1b-a52d-41bf69b0e132"
        alt="00000_000003"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/efe8204f-5620-4c09-b19b-76ebb3eea3c5"
        alt="00000_000003_depth16"
        width="224"
        height="224"
      />
    </td>
  </tr>
</table>

</div>

## Why do we not use other depth models?
Other depth models were tested (such as [Marigold](https://marigoldmonodepth.github.io/)) but performed worse than Depth Anything v2  
Depth Anything v2 is considered a state-of-the-art monocular depth estimation model and worked best for our setup  

## Depth datasets
Similar to the problem we had with finding lowlight datasets, we had difficulty finding ones we could use.

These datasets are what we are looking for, however we could not gain permission to use these in the time that we had for this project:<br>
[Lock3dface](https://irip.buaa.edu.cn/lock3dface/index.html) <br>
[Eurecom](https://rgb-d.eurecom.fr)<br>
[Vap](https://vap.aau.dk/rgb-d-t-based-face-recognition)

<br><br>

*[Depth Anything v2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2)*

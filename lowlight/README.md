# Lowlight README
## What is in this repo?
- Scripts to plug into the [DPR repo](https://github.com/zhhoper/DPR) to get synthetic lowlight images (this data is used in our final version)
- Script to run a filter-based approach for generating synthetic lowlight data (this was **NOT** used in our final version)

## What is DPR?
DPR (Deep Portrait Relighting) is a deep single-image portrait relighting model that uses neural networks to modify the illumination on a single face photograph. It can simulate new light sources, directions, and intensities from just one input image.  
[More Info](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhou_Deep_Single-Image_Portrait_Relighting_ICCV_2019_paper.pdf)

## What is our lowlight data?
Lowlight data from the [UMDFaces](https://www.kaggle.com/datasets/karthikssalian/umdfaces) dataset is created from the DPR model using custom parameters per lighting level (parameters are marked in the script).  
Images were upscaled to 512x512 → DPR lowlight generator → downscaled back to 112x112 (because DPR was trained on that image size).  

There are 7 different lighting SH [(spherical harmonics)](https://en.wikipedia.org/wiki/Spherical_harmonics) per image per lowlight class.  
These SHs were preset in the DPR repo.  
*The SH files are .txt files that describe where the synthetic lighting is coming from (direction/angle).*

So we have:  
**367,888 × 7** bright images  
**367,888 × 7** dim images  
**367,888 × 7** dark images  
**367,888 × 7** very dark images  
= ***10,300,864*** total synthetic lighting images

Naming format: `{subdir number}_{image number}_sh{number}.jpg`

This synthetic data fits in our project because we need the same exact image, and the only thing that differs is the lighting condition. 

DPR only works on face images with good lighting and a detectable face. So datasets where the images are already in lowlight cannot be made brighter, as it will significantly discolor the face.

### Notes:
- UMDFaces lowlight subdirectories mirror the original image directory from UMDFaces
- `dimv2` is the new dim setting because the original dim looked too dark
- UMDFaces dataset has 367,888 images
- Data is stored in Google Drive

## Example images using DPR
<div align="center">
<table>
  <tr>
    <th align="center">Original</th>
    <th align="center">Bright</th>
    <th align="center">Dim</th>
    <th align="center">Dark</th>
    <th align="center">Very dark</th>
  </tr>
  <tr>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/454e60a1-fcef-45f8-a229-ed67e77b16ae"
        alt="000003 original"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/fe988aaa-9875-4c1d-a539-fbd8461ece94"
        alt="000003 bright"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/ecf94c9a-a13c-4d47-9c33-027337c780f5"
        alt="000003 dim"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/96d2bb58-32aa-4d06-bec8-7344239de0bc"
        alt="000003 dark"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/a6eee12e-3623-4423-b1e9-bdc62817eb00"
        alt="000003 very dark"
        width="224"
        height="224"
      />
    </td>
  </tr>
</table>
</div>

Images are `00000_000003_sh0` under different lighting conditions.

## More about the filters / other methods
The filter approach was the first attempt at creating synthetic lowlight data. This method used multiple filters such as adjusting the illuminance, vignette, hue, black level, and noise. Each lighting level had a range of intensity for each filter/effect to simulate that lighting, and was adjustable.

Noise included ISO grain, motion blur, Gaussian noise, Poisson noise, salt & pepper, and speckle. Each image had a 20% chance to have a type of noise added.<br>
We decided to include a chance of noise so the classifier could avoid overfitting. The random noise option could be switched on/off.

### Problems with filter method
When training a lowlight image classifier with this data, the classifier mainly learned to recognize the filters instead of actual lighting levels. This caused it to perform well on the synthetic filter data, but fail badly on real images.

In addition, the images produced were not very realistic. Filters affected the entire image uniformly, so the results looked obviously augmented.

### Other methods
Other models that adjust lighting for face images are scarce. There were a few methods such as [Difareli](https://github.com/diffusion-face-relighting/difareli_code), [IC-Light](https://github.com/lllyasviel/IC-Light), and [FaceLit](https://machinelearning.apple.com/research/neural-3d-relightable), but they all presented problems.  

Some issues were:
- Repositories weren’t fully open-source
- No pre-trained models were provided
- Broken links to data needed to train models
- Missing key components
- Broken or outdated dependencies

## Example images using filters
<div align="center">

<table>
  <tr>
    <th align="center">Dim</th>
    <th align="center">Dark</th>
    <th align="center">Very dark</th>
  </tr>
  <tr>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/9ae8ac89-1495-4d60-8956-1c9ab89e400f"
        alt="000003_lowlight_dim"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/7a93c9a8-7b19-448a-afb3-ac38305b1801"
        alt="000003_lowlight_dark"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/49edc27d-7a49-44bf-8fd5-fb7cd70bc3b5"
        alt="000003_lowlight_verydark"
        width="224"
        height="224"
      />
    </td>
  </tr>
</table>

</div>

## Other datasets
There were no exact datasets we could use for the main part of the project to build the co-learning embeddings since we needed the same exact image with different lighting. 

There were a couple that were close, but couldn't be used such as: <br>
- [CMU Multi-PIE dataset](https://cmu.flintbox.com/technologies/67027840-27d5-4570-86dd-ad4715ef3c09) - too expensive to acquire $$$ <br>
- [Faces96 lowlight](https://gitlab.scss.tcd.ie/manchans/Facial_Recognition_tensorflow/-/tree/master/Dataset/essex/faces96) - only lowlight / low quality images <br>
- [Flickr Faces](https://www.kaggle.com/datasets/imcr00z/flickr-faces-70k-thumbnails-128x128) - mix of too bright and too dim 

Due to the scarcity of the data we were looking for, using DPR to create our own synthetic data with UMDFaces was the best option. It also enabled us to focus on just using UMDFaces, which made it easier for the entire pre-processing pipeline and was more streamline. 

<br><br>

*[DPR GitHub](https://github.com/zhhoper/DPR)*

# Lowlight Classifier README
## What is in this repo? 
- Final version approach using resnet18 and an adapter
- Previous approaches

## What is this?
The purpose of this is to make a classifier that is able to classify face images on lighting categories bright, dim, dark, and very dark. 

- **0 → bright**
- **1 → dim**
- **2 → dark**
- **3 → very dark**<br>

*Note: Only the adapter at the end can have a 'very dark' prediction*

## Datasets
Originally the data used to train the previous approaches used the entire 112x112 face image from UMDFaces. We also needed to mitigate any darker misclassifications for people with darker skin tones / dark background / dark hair. 

The problem with acquiring lowlight datasets was discussed in the lowlight directory readme.

We found this [FIIQA repo](https://github.com/zhanglijun95/FIIQA) that had synthetic relighting on a variety of faces and angles. It was similar to our DPR images, but they had cropped out everything but the person's face. 
This gave us the idea to do the same thing with the generated DPR images to help mitigate the worries we had for misclassification. 

**[The DPR image pipeline:](data_prep/oval_cutout_copy_subdirs.py)**<br>
&emsp;Detect facial landmarks with MediaPipe FaceMesh → <br>
&emsp;Map landmarks back to original image coordinates →<br>
&emsp;Compute convex hull of landmark points →<br>
&emsp;Slightly shrink hull inward →<br>
&emsp;Fill hull to create a binary face mask →<br>
&emsp;Apply mask to original image (bitwise AND) →<br>
&emsp;Save masked face cutout

The FIIQA dataset had rectangular images, so there is a [processing script](data_prep/pad_and_resize_112.py) to make them squares (fill in space with black) and then downsample to 112x112 to keep it consistent with our DPR data.

## FIIQA Examples
<div align="center">
<table align="center">
  <tr>
    <th align="center">Bright</th>
    <th align="center">Dim</th>
    <th align="center">Dark</th>
  </tr>
  <tr>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/9b39c732-c7a4-4450-8b93-290c4883a285"
        alt="bright"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/b711e2aa-44fe-4c2e-b7c0-582e18e208ad"
        alt="dim"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/3487b4f1-4458-4331-8d7e-1f02242a99c0"
        alt="dark"
        width="224"
        height="224"
      />
    </td>
  </tr>
</table>
</div>

## Cropped DPR Examples
<div align="center">
<table align="center">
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
        src="https://github.com/user-attachments/assets/14bb0878-047f-4fdf-a4cc-e17e9c64545b"
        alt="00000_000003 original"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/944fc53d-4e67-455a-8f54-ef3f917c596c"
        alt="00000_000003 bright"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/b1a03ab0-e485-42e0-aded-c97ce1699e78"
        alt="00000_000003 dim"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/e95d8478-0e7f-450c-a3e8-e2ce4afc527b"
        alt="00000_000003 dark"
        width="224"
        height="224"
      />
    </td>
    <td align="center">
      <img
        src="https://github.com/user-attachments/assets/7f0b3c86-4d71-4265-a725-6a0fc3d5d6e6"
        alt="00000_000003 very dark"
        width="224"
        height="224"
      />
    </td>
  </tr>
</table>
</div>

## Current (final) approach
Use both our DPR face cutouts, and FIIQA dataset to train a resnet18. 

For our DPR face cutout data, we decided to omit the original rgb as well as the very dark images. 
The reason to omit the regular images is because not all of the images are bright, so the post processing with DPR helps with keeping everything in the category it's intended for. 
The very dark data was omitted because the FIIQA dataset did not include very dark labels / images, so we didn't want an uneven distribution of data; they were also a bit distorted and would likely throw off the classifier outputs.

**In the [`training script`](train_resnet18.py) we:**<br>
&emsp;GUI select bright/dim/dark folders → <br>
&emsp;build labeled manifest → <br>
&emsp;load IlluminationDataset → <br>
&emsp;train 3-class ResNet-18 (dark/dim/bright) → <br>
&emsp;save best model + report test accuracy

Then we add a lightweight adapter at inference time to add a **4th class (very_dark)**:
- The ResNet-18 still predicts 3 classes: dark / dim / bright
- If the model predicts dark, we compute the average luminance of the detected face region
- If the luminance is below a threshold, we re-label **dark → very_dark**

## Prediction pipeline (inference)
The inference script is: [`prediction_pipeline_with_verydark.py`](prediction_pipeline_with_verydark.py)

**Pipeline summary:**<br>
&emsp;Read 112x112 image →<br>
&emsp;Detect face landmarks with MediaPipe FaceMesh →<br>
&emsp;Create convex-hull face mask →<br>
&emsp;Mask the image to keep mostly face pixels →<br>
&emsp;Normalize and run ResNet-18 (3-class) →<br>
&emsp;If predicted dark, compute face luminance and optionally re-label to very_dark

### Very dark threshold
`VERY_DARK_LUM_THRESH` controls how strict the very_dark label is:
- Smaller threshold → harder to be labeled very_dark
- Larger threshold → easier to be labeled very_dark

## Unit tests
To avoid silent failures, we include unit/sanity tests that:
- Create synthetic 112x112 images (black/white/gray)
- Run them through the prediction pipeline
- Confirm the pipeline does not crash and that FaceMesh doesn't detect a face

## Previous approaches
We tried a few approaches before the final one:
- **Full-image classifier (no cropping / no mask)**  
  This tended to learn shortcuts such as background darkness / hair / clothing instead of just illumination on the face.
- **Filter-based synthetic lowlight (pre-DPR)**  
  The classifier learned to detect filters rather than real lighting differences.
- **ViT**  
  Fine-tuned Google's vit-base-patch16-224, but it was heavier/slower and didn't natively work with 112x112 images.

<br><br>

*[FIIQA GitHub](https://github.com/zhanglijun95/FIIQA)* <br>

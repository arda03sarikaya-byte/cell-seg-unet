# Walkthrough

This text explains the code to a biologist who knows Python and has not used deep learning.

## The task

The input is one grey image of stained nuclei. The output is a label image: 0 for background,
and a different number for every nucleus. This is called instance segmentation. It is harder
than separating stain from background, because two touching nuclei must get two numbers.

The code does this in two steps:

1. The network gives every pixel one of three classes: background, interior, boundary.
2. Post-processing gives a number to each connected interior region. The boundary pixels
   between two touching nuclei keep their interiors apart.

## From file to network (`data.py`)

**Masks.** The first channel of a mask file holds a colour, with values from 0 to 3. Many
nuclei share one colour. Only touching nuclei are sure to have different colours. So
`decode_mask` gives a number to each connected region of one colour. It then removes regions
below 25 pixels. These are specks, and the original authors use the same limit.

**Target.** `instances_to_classes` marks the outermost pixels of each nucleus as boundary.
`classes_to_instances` is the way back: it labels the interiors, grows them by up to three
pixels, and keeps only pixels that the network called interior or boundary. It then removes
results below 25 pixels. On the real masks of the data set, going to classes and back
restores the nuclei almost perfectly: the object F1 is above 0.999 at every threshold in each
of the three subsets. So this format does not limit the scores in practice.

**Brightness.** `normalise` scales each image by its own 1st and 99.8th percentile. Nuclei
then have similar values in dim and bright images. A few hot pixels cannot distort the scale,
as they would with the plain maximum.

**Augmentation.** `random_crop_and_flip` cuts a random square and flips it at random. The
image and its classes always get the same change. A nucleus has no natural "up", so a flipped
image is as realistic as the original, and the network sees more variety.

## The network (`model.py`)

**Convolution.** A 3x3 convolution moves a small window over the image. At each position it
multiplies the nine values below the window with nine weights and adds them up. One set of
weights can react to an edge, another to a bright spot. Training finds the weights. Each set
of weights gives one output image, called a channel. In later layers the input has many
channels. The window then covers all of them, with nine weights for each input channel. The
same weights are used everywhere, so a nucleus is recognised in a similar way at any position.

**Batch norm and ReLU.** Batch norm rescales each channel to a similar range, which makes
training more stable. ReLU replaces negative values with zero. Without such a non-linear step,
many convolutions in a row could be replaced by one larger convolution.

**Encoder.** Each level applies two convolutions, then halves the image and keeps the largest
of every 2x2 pixels. With `--depth 4` the image is halved four times, and two more
convolutions follow at the lowest level. One position there depends on a region of 140 x 140
input pixels. A typical nucleus here is about 30 pixels wide. So the network can see a nucleus and
its neighbours. The price is that exact positions are lost.

**Decoder.** Each level doubles the image size with a transposed convolution, then applies two
convolutions. At the end, the output has the size of the input.

**Skip connection.** The decoder knows roughly what is where, but its picture is blurred. The
encoder still has the sharp version of the same level. The skip connection puts both on top of
each other as extra channels (`torch.cat`). The next convolutions combine "this region is a
nucleus" with "the edge is exactly here".

**Head.** A 1x1 convolution turns the channels of each pixel into three scores, one per class.
The highest score wins.

**Padding.** An image of 520 pixels cannot be halved four times without a remainder. `forward`
extends the image by mirroring its edge, and cuts the extra pixels off at the end.

## The loss (`losses.py`)

The loss is one number that says how wrong the network is. Training changes the weights in the
direction that makes it smaller.

- **Cross-entropy** looks at each pixel alone. It is the negative logarithm of the probability
  that the network gave to the correct class, averaged over all pixels. A confident mistake
  costs a lot.
- **Dice loss** looks at each class as a whole, over all crops of the batch. It is one minus
  the Dice score of the class (see the metrics below), and every class counts the same. It uses
  the predicted probabilities, because a hard choice of one class has no useful gradient.

The boundary class covers only about 2.5 % of all pixels in this data set. With cross-entropy
alone, a network that ignores boundaries would lose little. Dice loss makes this expensive.
Dice loss alone gives less even gradients, so the code uses the sum of both.

## Training (`train.py`)

One epoch takes one random crop of each training image. After each epoch, the network
predicts the full validation images. The checkpoint with the best mean object F1 is kept.
The choice uses object F1 because separate nuclei are the goal. Test images are used only
by `evaluate.py`.

## The metrics (`metrics.py`)

- **Pixel Dice** is twice the shared area divided by the sum of both areas. **Pixel IoU** is
  the shared area divided by the combined area. Both compare nucleus with background, and 1
  is perfect. The pixels of all images are counted together. Both metrics hardly notice when
  two nuclei are merged into one.
- **Object F1** counts nuclei. A predicted nucleus is correct if its IoU with a true nucleus
  is above a threshold. Predictions without a partner are false positives. True nuclei without
  a partner are false negatives. F1 is `2 TP / (2 TP + FP + FN)`, with the counts added up over
  all images. A nucleus that is missed,
  split or merged lowers it. A low threshold asks "was it found?", a high threshold asks
  "is the outline exact?". The mean over all thresholds summarises both.

## Why these choices

| Choice | Reason | Price |
|---|---|---|
| Three classes | Separates touching nuclei with simple post-processing | One gap in a predicted boundary merges two nuclei |
| Padded convolutions | Output and input have the same size, simple code | Predictions near the image edge rely on artificial pixels |
| Batch norm | More stable training | Depends on the batch, so very small batches are noisier |
| Cross-entropy plus Dice | Handles the rare boundary class | Both terms have equal weight, which was not tuned |
| Adam optimiser | Adapts the step size of each weight | The learning rate must still be chosen |
| Flips and crops only | Easy to check, realistic for nuclei | Less variety than with elastic deformation |
| Official split | Same test images as other work | One fixed split shows no variation between splits |
| All images in memory | No loading code in worker processes | Would not work for a very large data set |
| No default run sizes | Each run is a deliberate choice | Longer command |

## Known limits

- An image without nuclei is also scaled to the range 0 to 1, which amplifies its noise. The
  data set has three such images: two for training, one for validation.
- A nucleus so thin that it has no interior pixel cannot be recovered.
- All images come from one experiment with one cell type. A good test score would not show
  that the model works on other microscopes or tissues.
- If no crop of a batch has a nucleus, the Dice loss of the two nucleus classes stays high until
  their predicted probabilities are almost zero everywhere. Very small batches make this more
  likely.
- The same seed fixes the random choices, but the results can still differ slightly. Devices
  round differently, and some GPU operations are not deterministic even on one device. The code
  does not switch on the deterministic mode of PyTorch.

## Ten interview questions

**1. Why a U-Net and not a plain stack of convolutions?**
A pixel can only be classified with context, and a plain stack needs many layers to see a large
region. The U-Net gets context cheaply by halving the image. The skip connections bring back
the detail that halving removes.

**2. What happens if you remove the skip connections?**
The decoder must rebuild all positions from the smallest feature maps. Regions would still be
found, but outlines would be blurred. Thin boundaries between nuclei would suffer most.

**3. Why predict a boundary class?**
With only two classes, touching nuclei form one connected region and get one number. The
boundary class keeps their interiors apart, so connected-component labelling can count them.

**4. Why is pixel Dice not enough?**
Two merged nuclei can have almost perfect pixel overlap, because only a few pixels between them
are wrong. For counting or measuring nuclei this is a serious error. Object F1 shows it.

**5. How are Dice and IoU related?**
For one pair of masks, `Dice = 2 IoU / (1 + IoU)`. Dice is never lower than IoU, and both rank
predictions in the same order. An IoU of 0.5 is a Dice of about 0.67.

**6. Why does the matching need no assignment algorithm?**
Predicted nuclei do not overlap each other. If one of them has an IoU above 0.5 with a true
nucleus, it covers more than half of it. No second prediction can do the same. The argument
also holds the other way round, so matches are one-to-one.

**7. Why does the mask need special care in augmentation?**
It must get exactly the same crop and flips as the image. Otherwise the network learns from
wrong labels. A test gives every pixel its own value and uses the same values as the mask, so
that any shift is noticed.
Crops and flips also move pixels without interpolation, so class numbers stay valid.

**8. How do you prevent information from leaking into the test score?**
The three image lists do not share an image. Weights are fitted on training images, and the best
epoch is chosen on validation images. The checkpoint stores its split, so evaluation uses the
matching test list. The rule for the user is to run the test only once the settings are final.

**9. What does `model.eval()` change here?**
Only batch norm. In training it uses the mean and variance of the current batch. In evaluation
it uses running averages from training, so the result for one image does not depend on the
other images in the batch. It does not switch off gradients. `torch.inference_mode()` does that.

**10. What would you try next?**
First repeat the training with several seeds, to see how large random differences are. Then
change one thing at a time: a wider boundary target, elastic deformation, or a higher weight
for the boundary class. Each change is judged on the validation images.

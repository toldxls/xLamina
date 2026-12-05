# What changed in xLamina

The newest version first. In the program: Help > What's new.

## 1.3.0 (5 December 2026)

**The window**

- **Save as…** is above the picture, beside Compare and Retouch. **Open…** has an outline and is larger.
- The mouse wheel changes a setting only after that setting was clicked. Over a list or a number it scrolled the panel and changed the setting on the way: Output could go to Half resolution unnoticed.
- **Field of view** is kept for each folder, to four decimals. A folder opened for the first time starts at "unknown", with the value last used one click away.
- The Advanced rows are called **Fine focus range** and **Fine focus window** (they were "Refine range" and "Refine window", like the compare window's Refine, which is another thing).
- Open output folder is Ctrl+E; Show mask in the compare window is Shift+M. Each shared its key with another command, and such a key did neither.

**Renders that went wrong without a word**

- A ticked frame that cannot be opened (deleted, on a drive that is gone, exported again at another size) stops the render before it starts. The frames are named, unticked and shown grey. Before, the render went on without them.
- When the graphics card's memory runs short and the render goes on in strips or at a coarser depth resolution, the progress line says so while it happens, and the Done line, the geometry report and the name Save as offers say so afterwards.
- Before a render replaces B.tif or C.tif of an earlier render in the output folder, it asks: keep the earlier files (renamed with their time) or replace them. The answer can be made the rule (File > Preferences > General).
- A render that is cancelled or fails writes nothing into the output folder: no report beside another render's images. Cancel during the last stage no longer writes the files.
- A half-resolution render has `_half` in the name Save as offers, and the Done line says so.
- The dust map, when it is a file of the open folder, is listed grey and is never stacked. It stayed a ticked frame until the folder was opened again.
- Opening another stack asks first when work would be lost (a render that is in no file, unsaved retouching, a changed list), and looks at the new folder before it closes the open one.
- Measured lines keep their places on the specimen when the picture goes from an output to a frame and back.
- **Make composite** by method B of two to six images gave the first image. It now takes from each image.
- A sweep that ended before its first variant opened the sweep made before it.

**Retouch and the compare window**

- **Undo** and **Reset** reach back through a change of the image painted from. Before, picking another image made the strokes so far final.
- Reset asks first. Leaving Retouch, or closing the window, asks when something is not saved, and names it: strokes, regions rendered again, regions only marked.
- Closing the window ends Retouch. It used to stay on, on its old image, whatever was rendered meanwhile.
- A render that finishes while the window is open joins the list at once; the outputs of the render before stay under their name and time.
- Retouching takes an output's 16-bit data from the render itself. It read the file of that name in the output folder, which could be another render's.
- An image painted from that is in another colour space than the result is converted first. An image that is in memory at 8 bits only says so.
- A double-click in the list no longer changes the right pane on its way to the left one.
- Space (the look at the source) and [ ] (the brush's size) work after a click in the list too.

**Messages**

- "Cancelling" stays in the progress line until the render has stopped. Messages such as "A render is running" stay long enough to be read.
- A failed Save as, a failed Refine and a failed composite say so in a box, with the reason.
- An error of the graphics driver during the alignment is said as that; out of memory before the stacking begins gets advice that fits.
- Esc in a running benchmark stops it as the close button does.
- The scale bar in automatic units reads "1 mm", not "1.000 mm".

## 1.2.0 (15 November 2026)

- **B** is composed another way: each pixel comes from the frame its depth map names, with a short blend between neighbouring frames. The blurred band beside sharp crystals is narrower, and faint detail near them (striations, small crystals in haze) is kept.
- B's defaults changed with it: depth resolution 1/4; the smoothing of flat regions and the volume aggregation are off.
- **Advanced** has four settings in place of thirteen: Depth resolution, Refine range, Refine window, Edge fade. Advanced settings stored by an earlier version are not carried over.
- The tooltips of the render settings say what a larger and a smaller value does.
- Refine window moves in steps of 0.5 px.
- B's composition pass is about a third faster.

## 1.1.1 (15 November 2026)

- **Live view:** every frame of the stack is shown, in order and at an even pace, in each pass. Before, it showed a third to a half of them at uneven steps.
- At **Full**, each view is made on the screen's own pixels at any zoom, from averaged pixels. It no longer looks grainy, or half as fine between 50 and 67 %.
- Fixed: after a sweep, or a render that was cancelled or failed, the main pane kept a small preview that looked like a low-resolution image. It now goes back to the output or the frame it showed before.
- **Retouch:** the brush circle is red while the image painted from is not the result's size (the brush paints nothing then).
- The live view's label names the frame on screen.

## 1.1.0 (15 November 2026)

- **Refine** works on any output of the last render (B, C, CBn …), not only B. Its row is always shown and says what it needs.
- **Clone brush** in Retouch: copies from another place of the image, matched in colour and brightness, for dust specks. Press C, Alt + click the place to copy from, paint.
- **Make composite:** the methods are chosen under Methods (B, C and CBn to begin with). An image of another size, such as another program's stack of the same frames, is lined up first.
- **Compare window:** each toolbar row has a colour, strong while its mode is on. Hide frames takes the stack's frames out of the list. A saved retouch keeps the field of view in its name.
- While retouching, picking another image for the left pane moves the retouch to it. A tool that cannot do what was asked says why beside the cursor.
- Fixed: a brush stroke stayed open when a tool's shortcut was pressed during the drag.
- **Help > What's new** shows this list.

## 1.0.16 (14 November 2026)

- **Compare window** with 2, 3 or 4 panes; retouch from any pane.
- The stack's frames in the list, lined up with the outputs. **Frame here** finds the frame that is sharpest at a spot.
- **Refine:** marked regions of B rendered again with more weak detail.
- **Make composite:** finished images stacked again as if they were frames.
- Align and Align here for an image of another crop or scale; units for measured lines and the scale bar.
- B on stacks of fewer than 192 frames: fewer blobs on flat crystal faces.

## 1.0.13 to 1.0.15 (14 November 2026)

- Depth map (developer controls): a click holds a layer; the arrow keys step through the layers. Also in the compare window.
- Measure in the compare window.
- Open… lists developed images only; raw files are a choice in the file type box.

## 1.0.10 to 1.0.12 (14 November 2026)

- A scale bar in the viewers, and Measure (M).
- Open… shows the photos: one photo opens its folder, several make a stack of just those.
- Dust map: a window shows what is found; the C outputs are corrected too.
- Live view: Full, at the screen's real pixels.

## 1.0.8 and 1.0.9 (14 November 2026)

- **Dust map:** File > Set dust map takes a photo of a white background and removes the sensor's dust from every frame.
- A stack of chosen files; a folder of more than 500 images asks first.

## 1.0.7 (14 November 2026)

- Runs on more PCs: its own GPU code for RTX 30, 40 and 50 cards, less memory on small cards.
- A failed render says what happened and what to try. A session log; Help > Report a problem.
- The manual: Help > Manual (F1).

## 1.0.6 (14 November 2026)

- The depth map in colour (developer controls), with the frame under the cursor.
- Stacks too large for the graphics cards' memory render in strips.

## 1.0.2 to 1.0.5 (11 November 2026)

- Fixed in 1.0.2: at each start, earlier versions deleted files with `.old` in their name in the program's folder.
- Folders and files with names in any script open and render.
- Updates are taken only from this project's releases, and checked.
- The zip holds one folder, xLamina.

## 1.0.1 (11 November 2026)

- Compressed TIFF frames (LZW, ZIP, PackBits).
- Batch render: several folders one after the other.
- A PC without a usable NVIDIA card is told so. Damaged TIFF files are refused.

## 1.0.0 (9 November 2026)

- GPU alignment with the rolling-shutter correction, the depth-map output B, the pyramid output C, a geometry report, and the window with its live view.

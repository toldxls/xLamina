# What changed in xLamina

The newest version first. In the program: Help > What's new.

## Next version

- **Frame list:** **Sort** and **Remove** are above the list. Ctrl + click and Shift + click select several rows; Delete takes them out of the list, and so do Remove's entries for the unticked frames and the greyed files. The files stay on disk. **Ctrl + Z** undoes the last change to the list (a row dragged, a sort, rows removed, ticks); Ctrl + Y does it again.
- **B, background beside bright crystals:** plain background on the dark side of a bright edge is taken from a frame that edge's blur has not reached, so the pale band beside crystals is narrower. Advanced > **Keep edge glow off the background**, checked by default.
- **Depth resolution 1/2** measures the focus at two sizes of detail. Fewer dark soft patches inside broad crystals than before. 1/4 stays the default.
- **Compare window, the list:** Ctrl + click and Shift + click select several images. **Remove** (or Delete) takes them out of the list, **Clear** empties it. A click on a column's heading sorts.
- **Compare window, the list, more:** the arrow keys show the row they move to. A **Pane** column says which pane shows each image (L, R, 3, 4), a **Size** column its size in pixels; Change is there only with a sweep. Drag rows into another order, or onto a pane to show the image there. The files added are in the list again next time.
- **Compare window, the buttons:** **Add image(s)…** comes first, outlined; Add frames and Open sweep follow it.
- **Refine:** More detail now changes what a region looks like. Each small feature gets its own frame and the fade between frames is shorter; Low, Medium and High go from a little crisper to the crispest. Before, a refined region differed from the render in under 2 % of its pixels.
- **Geometry report:** short by default: size and crop, µm/px and field of view, scale spread, the frames flagged, time and folder. **Details** shows the rest.
- **Fixed:** a render in the window failed on a card with little free memory where the same stack rendered from the command line. It now needs less memory there, and renders in strips when the card is still short.
- **Fixed:** an image removed from the compare list while a file was being read could put that file's picture in another row.

## 1.3.1 (5 December 2026)

- **Field of view** is set to two decimals again.

## 1.3.0 (5 December 2026)

- **Save as…** is above the picture, beside Compare and Retouch. **Open…** has an outline.
- A ticked frame that cannot be opened stops the render and is named. Before, the render went on without it.
- When the graphics card's memory runs short, the progress line and the Done line say how the render went on.
- A render asks before it replaces B.tif or C.tif of an earlier render. A cancelled or failed render writes nothing.
- The mouse wheel changes a setting only after a click on it.
- **Field of view** is kept for each folder. A new folder starts at "unknown", with the last value one click away.
- Opening another stack asks first when work would be lost.
- **Retouch:** Undo and Reset reach back through a change of the image painted from. Leaving Retouch, or closing the window, asks when something is not saved.
- **Compare window:** a new render joins the open window; the outputs before it stay under their name and time.
- Advanced: "Refine range" and "Refine window" are now **Fine focus range** and **Fine focus window**. Open output folder is Ctrl+E; Show mask is Shift+M.
- Fixed: Make composite by method B of two to six images gave the first image.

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

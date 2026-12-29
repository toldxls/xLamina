# What changed in xLamina

The newest version first. In the program: Help > What's new.

## 1.7.0 (29 December 2026)

- **Outputs:** B, C and CBn are the standard outputs, ticked at the first start of this version. The others are ticked in Preferences > General > Extra outputs (with Developer controls on).
- **Output files:** rendering the same photos again replaces their files without asking. Another stack's files are left alone: that render gets its own folder inside the output folder, named after its frames.
- **Panorama:** tick two or more images that overlap each other in the compare window's list and press **Make panorama**. The tiles are found in each other, moved into place, matched in brightness and joined into one image, written beside the first tile.
- **Make composite** no longer takes a later render's file for an earlier one's.

## 1.6.0 (12 December 2026)

- **Frame graph** (F7, beside Check frames): each frame's shift, sharpness and warp against the shot number, in the list's colours; frames can be dropped on the graph, and a stack set against an earlier one.

## 1.5.1 (11 December 2026)

- **Shifted frames:** after a stage move only the first frame is flagged. A frame that jumped and came back is flagged alone.
- **PCs with 16 to 32 GB of memory:** renders after a check start sooner.
- **When xLamina closes on an error:** the next start says so and offers a report.
- **Very long stacks:** refused at once, with the number of frames that fit.
- **Safer** with damaged TIFFs, sweep folders and release notes from elsewhere.

## 1.5.0 (11 December 2026)

- **Check frames** (Render menu, toolbar, F6): finds the shifted, soft and warped frames in seconds, without a render. The list is coloured and the three Drop buttons work as after a render. In the toolbar they sit in one outline, each Drop button in its flag's colour; Check frames is filled while a ticked frame has not been checked.
- **Renders after the first start sooner:** the alignment keeps what it measured. With the same frames it is not repeated (about half a second instead of 8 to 24 s for 200 to 500 frames); after frames are dropped only the neighbours of the gaps are measured again (a quarter to a third of the time). The result is the same as a fresh alignment's.
- **Shifted frames:** the frame after a dropped one is no longer flagged. A step across unticked frames is judged against that many frames of the stack's drift.
- **A cancelled render** keeps the flags the check before it found.
- **Frame popup:** shorter. Each measure has a line with its limit, and each flag a sentence.
- **Tooltips:** the name of a setting shows that setting's tooltip.

## 1.4.1 (7 December 2026)

- **Depth resolution 1/2:** the dark soft patches inside smooth crystals are gone. Sensor noise, strongest in the darkest frames, was taken for fine detail there; each frame's noise is now measured and left out.
- At the default 1/4, B and C render as in 1.4.0.

## 1.4.0 (7 December 2026)

- **B, background beside bright crystals:** plain background on the dark side of a bright edge comes from a frame that edge's blur has not reached, so the pale band beside crystals is narrower. Advanced > **Keep edge glow off the background**, checked by default.
- **Frame list:** **Sort** and **Remove** are above the list. Ctrl + click and Shift + click select several rows; Delete takes them out of the list, and the files stay on disk. **Ctrl + Z** undoes the last change to the list (a row dragged, a sort, rows removed, ticks); Ctrl + Y does it again.
- **Compare window, the list:** Ctrl + click and Shift + click select several images; **Remove** (or Delete) takes them out, **Clear** empties the list. A click on a column's heading sorts. The arrow keys show the row they move to. Drag rows into another order, or onto a pane. **Pane** and **Size** columns. The files added are in the list again next time.
- **Compare window, the buttons:** **Add image(s)…** comes first, outlined.
- **Refine:** More detail now changes what a region looks like. Each small feature gets its own frame and the fade between frames is shorter; Low, Medium and High go from a little crisper to the crispest.
- **Geometry report:** short by default. **Details** shows the rest.
- **Depth resolution 1/2** measures the focus at two sizes of detail: fewer dark soft patches inside broad crystals. 1/4 stays the default.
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

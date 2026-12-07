# Interface preview

This vector preview shows the current landing-page and detector-workbench layout. It is a
source-rendered design preview, not a browser screenshot. The benchmark figures are from the
recorded INT8 run. The workbench panel is intentionally empty: it does not depict inference.

![ConformalEdge-OD landing and workbench layout preview](assets/ui-layout-preview.svg)

Open the live local app with `python app.py` to run a real image through the detector. The app
does not bundle CODA imagery. A sample detection over a CODA frame is kept out of this public
repository because the dataset terms prohibit distributing the frame or a modified copy.

For measured, image-free result visuals, see [the results overview](../results/figures/results-overview.svg)
and [the benchmark charts](results.md).

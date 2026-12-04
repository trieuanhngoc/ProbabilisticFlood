# Licenses and credits

| Material | License |
|---|---|
| Source code, notebook code and plotting helpers | MIT |
| Authors' figures, trained weights, simulation results and documentation | CC BY 4.0, subject to the geographic-data exceptions below |

Full texts are in `LICENSE-MIT.txt` and `LICENSE-CC-BY-4.0.txt`. When reusing
figures or results, credit the authors, link the license and state any changes.

## Geographic data

- **Country outlines:** Natural Earth, Admin 0 Countries at 1:50 million scale.
  These layers are [public domain](https://www.naturalearthdata.com/about/terms-of-use/).
  Credit: Made with Natural Earth.
- **Figure A1 watersheds and rivers:** Matthew Heberger's
  [MGHydro / Global Watersheds](https://mghydro.com/watersheds/), using
  [MERIT-Hydro](https://doi.org/10.1029/2019WR024873) and
  [MERIT-Basins](https://doi.org/10.1029/2019WR025287). The files under
  `Results/FigureData/watersheds/` named `basins.geojson` and
  `CA-*_rivers.geojson` retain [CC BY-NC-SA 4.0](https://mghydro.com/watersheds/data/).
  Figure A1 contains these data; the general CC BY grant does not remove their
  attribution, noncommercial and share-alike conditions.
- **Figure 2 offshore islands:** © OpenStreetMap contributors. The island
  geometry in `Results/FigureData/domain/` derives from relations
  [17296617](https://www.openstreetmap.org/relation/17296617) and
  [17296618](https://www.openstreetmap.org/relation/17296618). It retains
  [ODbL 1.0](https://www.openstreetmap.org/copyright).

The source-data licenses are also stored in `Results/FigureData/licenses/`.
These exceptions apply to the identified geographic material, not unrelated
code or simulation results.

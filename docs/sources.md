# Source datasets

MATI is built from existing image datasets combined with taxonomic and trait resources. This page lists, for each
of the 11 domains, where each part comes from and under what terms.

- **Images and leaf labels:** each domain's image dataset (listed first below).
- **Hierarchy and attributes:** the taxonomic or trait resources.

The domains, sources and image licenses follow Table 5 of the paper.

MATI releases only its own episode annotations: world models, cases, candidate hypotheses and labels (see
`LICENSE-DATA`).

- **Images:** not redistributed. `scripts/rebuild_images.py` rebuilds them from each source (see `docs/IMAGES.md`).
- **Source annotations and trait data:** stay under the terms of their providers.
- **Your obligation:** check and follow each source's terms before using its images or data.

## Sources by domain

| Domain | Images and leaf labels | Hierarchy and attributes | Image license (paper Table 5) |
|---|---|---|---|
| Butterfly | Butterfly-200 [1] | Butterfly-200 hierarchy; LepTraits [2]; HOSTS (host-plant records) | None stated |
| CUB | CUB-200-2011 [3] | CUB-200-2011 taxonomy and part/attribute annotations | NC research |
| Dog | Stanford Dogs [4]; Oxford-IIIT Pet [5] (dog breeds only) | AKC breed data (breed groups and traits; `akc-data-latest.csv`) | NC (ImageNet terms) |
| Fish | Fish-Vista [6] | FishBase taxonomy; FishTraits [7]; Fish-Vista trait annotations | Per-image CC |
| LeafSnap | Leafsnap [8] | World Flora Online (WFO) taxonomy; TRY plant traits [9] | None stated |
| NABirds | NABirds [10] | NABirds hierarchy; AviList taxonomy; AVONET traits [11] | NC research |
| PlantNet300K | Pl@ntNet-300K [12] | World Flora Online (WFO) taxonomy; TRY plant traits [9] | Per-image CC |
| Aircraft | FGVC-Aircraft [13] | FGVC-Aircraft hierarchy (manufacturer, family, variant); FAA Aircraft Characteristics Database; ICAO Doc 8643 | NC research |
| Cars1000 | Car-1000 [14] | Car-1000 brand/model hierarchy | None stated |
| CompCars | CompCars [15] (web-nature data) | CompCars make/model hierarchy and attributes; FuelEconomy.gov; NHTSA vPIC | NC research |
| Fashion | Fashionpedia [16] | Fashionpedia ontology and attributes | annotations CC BY 4.0 |

**Table 5 key**
- NC: non-commercial.
- Per-image CC: each image keeps its contributor's Creative Commons license.
- None stated: the dataset gives no explicit license, so its images should be treated as all rights reserved.

**Not in Table 5**
- The "Hierarchy and attributes" column is summarized from the construction code (`construction/domains/`).
- Two resources are used by that code but are not listed in Table 5:
  - NHTSA vPIC (CompCars);
  - AKC breed data (Dog).

**Licenses of the non-image resources** were not checked for this page. Check the provider's current terms before
reuse:
- LepTraits, HOSTS, FishBase, FishTraits, WFO, TRY, AviList, AVONET;
- FAA, ICAO, FuelEconomy.gov, vPIC and the AKC breed data.

TRY data in particular are released under the TRY data-use rules.

## References

The entries follow the paper's bibliography. Resources without a paper citation are listed by name only:
- HOSTS (Natural History Museum, London);
- FishBase;
- World Flora Online;
- AviList;
- FAA Aircraft Characteristics Database;
- ICAO Doc 8643 (Aircraft Type Designators);
- FuelEconomy.gov;
- NHTSA vPIC;
- AKC breed data.

```bibtex
@inproceedings{chen2018butterfly200,
  title     = {Fine-Grained Representation Learning and Recognition by Exploiting Hierarchical Semantic Embedding},
  author    = {Chen, Tianshui and Wu, Wenxi and Gao, Yuefang and Dong, Le and Luo, Xiaonan and Lin, Liang},
  booktitle = {Proceedings of the 26th ACM International Conference on Multimedia (MM)},
  year      = {2018}
}

@article{shirey2022leptraits,
  title   = {LepTraits 1.0: A globally comprehensive dataset of butterfly traits},
  author  = {Shirey, Vaughn and Larsen, Elise and Doherty, Andra and Kim, Clifford A. and AlSulaiman, Faisal T. and
             Hinolan, Jasmine D. and Itliong, Maria G. A. and Naive, Mark A. K. and Ku, Minhyung and Belitz, Michael and
             Jeschke, George and Barve, Vijay and Lamas, Gerardo and Kawahara, Akito Y. and Guralnick, Robert and
             Pierce, Naomi E. and Lohman, David J. and Ries, Leslie},
  journal = {Scientific Data},
  volume  = {9},
  pages   = {382},
  year    = {2022},
  doi     = {10.1038/s41597-022-01473-5}
}

@techreport{wah2011cub,
  title       = {The Caltech-UCSD Birds-200-2011 Dataset},
  author      = {Wah, Catherine and Branson, Steve and Welinder, Peter and Perona, Pietro and Belongie, Serge},
  institution = {California Institute of Technology},
  number      = {CNS-TR-2011-001},
  year        = {2011}
}

@inproceedings{khosla2011stanforddogs,
  title     = {Novel Dataset for Fine-Grained Image Categorization},
  author    = {Khosla, Aditya and Jayadevaprakash, Nityananda and Yao, Bangpeng and Fei-Fei, Li},
  booktitle = {First Workshop on Fine-Grained Visual Categorization, IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2011}
}

@inproceedings{parkhi2012pets,
  title     = {Cats and Dogs},
  author    = {Parkhi, Omkar M. and Vedaldi, Andrea and Zisserman, Andrew and Jawahar, C. V.},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2012}
}

@inproceedings{mehrab2025fishvista,
  title     = {Fish-Vista: A Multi-Purpose Dataset for Understanding \& Identification of Traits from Images},
  author    = {Mehrab, Kazi Sajeed and Maruf, M. and Daw, Arka and Neog, Abhilash and Manogaran, Harish Babu and
               Khurana, Mridul and Feng, Zhenyang and Altintas, Bahadir and Bakis, Yasin and Campolongo, Elizabeth G. and
               Thompson, Matthew J. and Wang, Xiaojun and Lapp, Hilmar and Berger-Wolf, Tanya and Mabee, Paula and
               Bart, Henry and Chao, Wei-Lun and Dahdul, Wasila M. and Karpatne, Anuj},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {24275--24285},
  year      = {2025},
  doi       = {10.1109/CVPR52734.2025.02261}
}

@article{frimpong2009fishtraits,
  title   = {Fish Traits: A Database of Ecological and Life-History Traits of Freshwater Fishes of the United States},
  author  = {Frimpong, Emmanuel A. and Angermeier, Paul L.},
  journal = {Fisheries},
  volume  = {34},
  number  = {10},
  pages   = {487--495},
  year    = {2009},
  doi     = {10.1577/1548-8446-34.10.487}
}

@inproceedings{kumar2012leafsnap,
  title     = {Leafsnap: A Computer Vision System for Automatic Plant Species Identification},
  author    = {Kumar, Neeraj and Belhumeur, Peter N. and Biswas, Arijit and Jacobs, David W. and Kress, W. John and
               Lopez, Ida C. and Soares, Jo{\~a}o V. B.},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2012}
}

@article{kattge2020try,
  title   = {TRY plant trait database -- enhanced coverage and open access},
  author  = {Kattge, Jens and others},
  journal = {Global Change Biology},
  volume  = {26},
  number  = {1},
  pages   = {119--188},
  year    = {2020}
}

@inproceedings{vanhorn2015nabirds,
  title     = {Building a bird recognition app and large scale dataset with citizen scientists: The fine print in fine-grained dataset collection},
  author    = {Van Horn, Grant and Branson, Steve and Farrell, Ryan and Haber, Scott and Barry, Jessie and
               Ipeirotis, Panos and Perona, Pietro and Belongie, Serge},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {595--604},
  year      = {2015}
}

@article{tobias2022avonet,
  title   = {AVONET: morphological, ecological and geographical data for all birds},
  author  = {Tobias, Joseph A. and others},
  journal = {Ecology Letters},
  volume  = {25},
  pages   = {581--597},
  year    = {2022},
  doi     = {10.1111/ele.13898}
}

@inproceedings{garcin2021plantnet,
  title     = {Pl@ntNet-300K: a plant image dataset with high label ambiguity and a long-tailed distribution},
  author    = {Garcin, Camille and Joly, Alexis and Bonnet, Pierre and Affouard, Antoine and Lombardo, Jean-Christophe and
               Chouet, Mathias and Servajean, Maximilien and Lorieul, Titouan and Salmon, Joseph},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2021}
}

@article{maji2013aircraft,
  title   = {Fine-grained visual classification of aircraft},
  author  = {Maji, Subhransu and Rahtu, Esa and Kannala, Juho and Blaschko, Matthew and Vedaldi, Andrea},
  journal = {arXiv preprint arXiv:1306.5151},
  year    = {2013}
}

@article{hu2025car1000,
  title   = {Car-1000: A New Large Scale Fine-Grained Visual Categorization Dataset},
  author  = {Hu, Yutao and Li, Sen and Yan, Jincheng and Shao, Wenqi and Luo, Xiaoyan},
  journal = {arXiv preprint arXiv:2503.12385},
  year    = {2025}
}

@inproceedings{yang2015compcars,
  title     = {A large-scale car dataset for fine-grained categorization and verification},
  author    = {Yang, Linjie and Luo, Ping and Loy, Chen Change and Tang, Xiaoou},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {3973--3981},
  year      = {2015}
}

@inproceedings{jia2020fashionpedia,
  title     = {Fashionpedia: Ontology, segmentation, and an attribute localization dataset},
  author    = {Jia, Menglin and Shi, Mengyun and Sirotenko, Mikhail and Cui, Yin and Cardie, Claire and
               Hariharan, Bharath and Adam, Hartwig and Belongie, Serge},
  booktitle = {European Conference on Computer Vision (ECCV)},
  pages     = {316--332},
  year      = {2020}
}
```

Numbered references in the table: [1] chen2018butterfly200, [2] shirey2022leptraits, [3] wah2011cub,
[4] khosla2011stanforddogs, [5] parkhi2012pets, [6] mehrab2025fishvista, [7] frimpong2009fishtraits,
[8] kumar2012leafsnap, [9] kattge2020try, [10] vanhorn2015nabirds, [11] tobias2022avonet, [12] garcin2021plantnet,
[13] maji2013aircraft, [14] hu2025car1000, [15] yang2015compcars, [16] jia2020fashionpedia.

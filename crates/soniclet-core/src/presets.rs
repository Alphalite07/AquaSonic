//! Literature-backed regional bioacoustic species & detector preset packs for Soniclet v1.0.0 (2027).

use serde::{Deserialize, Serialize};

/// A single literature-backed species/acoustic target preset with recommended detector settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeciesPreset {
    pub id: String,
    pub common_name: String,
    pub scientific_name: String,
    pub region: String,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub recommended_sample_rate_hz: u32,
    pub recommended_nfft: usize,
    pub recommended_detector: String,
    pub recommend_shrimp_veto: bool,
    pub call_duration_range_sec: (f64, f64),
    pub notes: String,
    pub citation: String,
}

/// A regional collection of literature-backed species & soundscape presets.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegionalPresetPack {
    pub pack_id: String,
    pub name: String,
    pub region_summary: String,
    pub presets: Vec<SpeciesPreset>,
}

/// Return all built-in regional preset packs (Arabian Sea & Indian Ocean, NE Pacific, NW Atlantic, Terrestrial).
pub fn list_regional_presets() -> Vec<RegionalPresetPack> {
    vec![
        arabian_sea_indian_ocean_pack(),
        ne_pacific_pack(),
        nw_atlantic_pack(),
        terrestrial_pack(),
    ]
}

/// Find a species preset across all regional packs by its unique `id` (case-insensitive).
pub fn find_preset_by_id(id: &str) -> Option<SpeciesPreset> {
    list_regional_presets()
        .into_iter()
        .flat_map(|pack| pack.presets.into_iter())
        .find(|p| p.id.eq_ignore_ascii_case(id))
}

fn arabian_sea_indian_ocean_pack() -> RegionalPresetPack {
    RegionalPresetPack {
        pack_id: "arabian_sea_indian_ocean".into(),
        name: "Arabian Sea & Indian Ocean Pack".into(),
        region_summary: "Coastal & pelagic Northern Indian Ocean, Arabian Sea, Bay of Bengal, and Sri Lankan waters (tropical snapping-shrimp & dense shipping soundscapes).".into(),
        presets: vec![
            SpeciesPreset {
                id: "sousa_plumbea".into(),
                common_name: "Indian Ocean Humpback Dolphin".into(),
                scientific_name: "Sousa plumbea".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 1_500.0,
                high_freq_hz: 18_000.0,
                recommended_sample_rate_hz: 96_000,
                recommended_nfft: 1024,
                recommended_detector: "WhistleMoan + ROCCA + ShrimpVeto".into(),
                recommend_shrimp_veto: true,
                call_duration_range_sec: (0.12, 1.8),
                notes: "Shallow coastal waters (<30 m); intense snapping-shrimp noise requires pre-detection impulse veto before whistle contour extraction and ROCCA RF classification.".into(),
                citation: "Van Parijs, S. M., & Corkeron, P. J. (2001). Vocalizations and behaviour of Pacific humpback dolphins Sousa chinensis. Ethology, 107(8), 701-716; Hoffman, J. M., et al. (2015). Bioacoustics of Sousa plumbea in the Western Indian Ocean, Marine Mammal Science.".into(),
            },
            SpeciesPreset {
                id: "tursiops_aduncus".into(),
                common_name: "Indo-Pacific Bottlenose Dolphin".into(),
                scientific_name: "Tursiops aduncus".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 3_000.0,
                high_freq_hz: 22_000.0,
                recommended_sample_rate_hz: 96_000,
                recommended_nfft: 1024,
                recommended_detector: "WhistleMoan + ROCCA + ShrimpVeto".into(),
                recommend_shrimp_veto: true,
                call_duration_range_sec: (0.15, 2.2),
                notes: "Higher mean frequency and richer frequency modulation / inflection counts than sympatric Sousa plumbea; use ROCCA 50-feature Random Forest for encounter-level separation.".into(),
                citation: "Gridley, T., Cockcroft, V. G., Hawkins, E. R., Blewitt, M. L., Morisaka, T., & Janik, V. M. (2014). Signature whistles in free-ranging populations of Indo-Pacific bottlenose dolphins, Tursiops aduncus. Marine Mammal Science, 30(2), 512-527.".into(),
            },
            SpeciesPreset {
                id: "neophocaena_phocaenoides".into(),
                common_name: "Indo-Pacific Finless Porpoise".into(),
                scientific_name: "Neophocaena phocaenoides".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 120_000.0,
                high_freq_hz: 145_000.0,
                recommended_sample_rate_hz: 384_000,
                recommended_nfft: 512,
                recommended_detector: "SPICE + PAMGuard NBHF Classifier".into(),
                recommend_shrimp_veto: true,
                call_duration_range_sec: (0.00004, 0.00015),
                notes: "Narrow-band high-frequency (NBHF) echolocation clicks centered near 130 kHz with minimal energy below 100 kHz; requires >= 300 kHz sampling.".into(),
                citation: "Li, S., Wang, K., Wang, D., & Akamatsu, T. (2005). Echolocation signals of the free-ranging Yangtze finless porpoise (Neophocaena phocaenoides asiaeorientalis). J. Acoust. Soc. Am., 117(5), 3288-3296.".into(),
            },
            SpeciesPreset {
                id: "kogia_sima".into(),
                common_name: "Dwarf Sperm Whale".into(),
                scientific_name: "Kogia sima".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 125_000.0,
                high_freq_hz: 135_000.0,
                recommended_sample_rate_hz: 320_000,
                recommended_nfft: 512,
                recommended_detector: "SPICE + PAMGuard NBHF Classifier".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.0001, 0.0003),
                notes: "Deep-slope NBHF click producer (~130 kHz peak, narrow 3 dB bandwidth ~8-12 kHz); longer click duration than porpoises.".into(),
                citation: "Merkens, K., Mann, D., Janik, V. M., Claridge, D., Hill, M., & Oleson, E. (2018). Clicks of dwarf sperm whales (Kogia sima). Marine Mammal Science, 34(4), 963-978.".into(),
            },
            SpeciesPreset {
                id: "arabian_sea_humpback".into(),
                common_name: "Arabian Sea Humpback Whale (Endangered)".into(),
                scientific_name: "Megaptera novaeangliae".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 150.0,
                high_freq_hz: 542.0,
                recommended_sample_rate_hz: 4_000,
                recommended_nfft: 1024,
                recommended_detector: "GPL + WhistleMoan".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (1.2, 5.5),
                notes: "Non-migratory Endangered Arabian Sea population; distinctive low-mid frequency song units (150-542 Hz, 1.2-5.5 s) recorded off Oman and western India.".into(),
                citation: "Cerchio, S., Willson, A., Muirhead, C., Minton, G., Collins, T., Baldwin, R., Willson, M. S., & Al Harthi, S. (2016). Preliminary report on long-term detection of Arabian Sea humpback whale vocalizations off Oman. IWC SC/66b/SH32.".into(),
            },
            SpeciesPreset {
                id: "nw_indian_pygmy_blue".into(),
                common_name: "NW Indian Ocean / Sri Lankan Pygmy Blue Whale".into(),
                scientific_name: "Balaenoptera musculus brevicauda".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 15.0,
                high_freq_hz: 110.0,
                recommended_sample_rate_hz: 2_000,
                recommended_nfft: 2048,
                recommended_detector: "GPL + BLED".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (15.0, 45.0),
                notes: "Three-part Sri Lankan song (~26-30 Hz pulsive unit, ~60 Hz harmonic, ~100 Hz tonal unit) and NW Indian Ocean Oman song type.".into(),
                citation: "Alling, A., Dorsey, E. M., & Gordon, J. C. D. (1991). Blue whales (Balaenoptera musculus) off the northeast coast of Sri Lanka. UNEP Marine Mammal Technical Report 3; Cerchio, S., et al. (2020). A new blue whale song-type described for the Arabian Sea and Western Indian Ocean. Endangered Species Research, 43, 495-515.".into(),
            },
            SpeciesPreset {
                id: "dugong_dugon".into(),
                common_name: "Dugong".into(),
                scientific_name: "Dugong dugon".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 1_000.0,
                high_freq_hz: 18_000.0,
                recommended_sample_rate_hz: 48_000,
                recommended_nfft: 1024,
                recommended_detector: "WhistleMoan + BLED + ShrimpVeto".into(),
                recommend_shrimp_veto: true,
                call_duration_range_sec: (0.05, 0.9),
                notes: "Short frequency-modulated chirps (3-8 kHz, 60-200 ms) and trills (up to 18 kHz) in shallow seagrass habitats with heavy snapping-shrimp clutter.".into(),
                citation: "Anderson, P. K., & Barclay, R. M. R. (1995). Acoustic signals of solitary dugongs: physical characteristics and behavioral correlates. Journal of Mammalogy, 76(4), 1226-1237; Ichikawa, K., et al. (2006). J. Acoust. Soc. Am., 119(6), 3726-3733.".into(),
            },
            SpeciesPreset {
                id: "indian_sciaenidae_chorus".into(),
                common_name: "Indian Coastal Sciaenidae Fish Chorus".into(),
                scientific_name: "Sciaenidae spp.".into(),
                region: "Arabian Sea & Indian Ocean".into(),
                low_freq_hz: 100.0,
                high_freq_hz: 1_200.0,
                recommended_sample_rate_hz: 8_000,
                recommended_nfft: 1024,
                recommended_detector: "FishChorus".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.2, 30.0),
                notes: "Nocturnal croaker/drum spawning choruses producing rhythmic low-frequency pulse trains (100-1200 Hz) peaking after dusk along Indian continental shelf waters.".into(),
                citation: "Mahanty, M. M., Latha, G., & Thirunavukkarasu, A. (2015). Analysis of Sciaenid fish choruses in shallow waters of the southwest coast of India. J. Acoust. Soc. Am., 138(3), 1860; Parsons, M. J. G., et al. (2016).".into(),
            },
        ],
    }
}

fn ne_pacific_pack() -> RegionalPresetPack {
    RegionalPresetPack {
        pack_id: "ne_pacific".into(),
        name: "NE Pacific Pack".into(),
        region_summary: "Eastern North Pacific & California Current (Scripps HARP / DCLDE benchmark soundscapes).".into(),
        presets: vec![
            SpeciesPreset {
                id: "ne_pacific_blue_bcall".into(),
                common_name: "NE Pacific Blue Whale B-Call".into(),
                scientific_name: "Balaenoptera musculus".into(),
                region: "NE Pacific".into(),
                low_freq_hz: 38.0,
                high_freq_hz: 54.0,
                recommended_sample_rate_hz: 2_000,
                recommended_nfft: 2048,
                recommended_detector: "TemplateMatch (BlueWhale B-Call) + GPL".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (8.0, 20.0),
                notes: "Classic 3rd harmonic downsweep (~48 -> 44 Hz) used in Scripps Triton spectrogram correlation and DCLDE benchmarks.".into(),
                citation: "Širović, A., Rice, A., Chou, E., Hildebrand, J. A., Wiggins, S. M., & Roch, M. A. (2015). Seven years of blue and fin whale call abundance in the Southern California Bight. Endangered Species Research, 28(1), 61-76.".into(),
            },
            SpeciesPreset {
                id: "fin_whale_20hz".into(),
                common_name: "Fin Whale 20 Hz Pulse".into(),
                scientific_name: "Balaenoptera physalus".into(),
                region: "NE Pacific".into(),
                low_freq_hz: 15.0,
                high_freq_hz: 30.0,
                recommended_sample_rate_hz: 2_000,
                recommended_nfft: 1024,
                recommended_detector: "FinWhaleIndex + BLED".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.6, 1.5),
                notes: "High-intensity ~20 Hz downsweep pulses forming regular inter-pulse-interval song bouts detectable on LTSAs.".into(),
                citation: "Watkins, W. A., Tyack, P., Moore, K. E., & Bird, J. E. (1987). The 20-Hz signals of finback whales (Balaenoptera physalus). J. Acoust. Soc. Am., 82(6), 1901-1912.".into(),
            },
            SpeciesPreset {
                id: "beaked_whale_zc_bb".into(),
                common_name: "Cuvier's & Baird's Beaked Whale".into(),
                scientific_name: "Ziphius cavirostris / Berardius bairdii".into(),
                region: "NE Pacific".into(),
                low_freq_hz: 20_000.0,
                high_freq_hz: 55_000.0,
                recommended_sample_rate_hz: 200_000,
                recommended_nfft: 512,
                recommended_detector: "SPICE + PAMGuard BeakedWhaleSweep".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.0002, 0.0004),
                notes: "Frequency-modulated upsweep clicks (~35-42 kHz for Zc, ~15-30 kHz for Bb) with regular ICI ~0.35-0.5 s.".into(),
                citation: "Baumann-Pickering, S., et al. (2013). Species-specific beaked whale echolocation signals. J. Acoust. Soc. Am., 134(3), 2293-2301.".into(),
            },
            SpeciesPreset {
                id: "killer_whale_orcinus".into(),
                common_name: "Killer Whale Pulsed Calls & Whistles".into(),
                scientific_name: "Orcinus orca".into(),
                region: "NE Pacific".into(),
                low_freq_hz: 500.0,
                high_freq_hz: 12_000.0,
                recommended_sample_rate_hz: 48_000,
                recommended_nfft: 1024,
                recommended_detector: "WhistleMoan + BLED".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.3, 2.5),
                notes: "Harmonic-rich discrete pulsed calls (500 Hz - 10 kHz) and stereotyped pod-specific whistles.".into(),
                citation: "Ford, J. K. B. (1989). Acoustic behaviour of resident killer whales (Orcinus orca) off Vancouver Island, British Columbia. Canadian Journal of Zoology, 67(3), 727-745.".into(),
            },
        ],
    }
}

fn nw_atlantic_pack() -> RegionalPresetPack {
    RegionalPresetPack {
        pack_id: "nw_atlantic".into(),
        name: "NW Atlantic Pack".into(),
        region_summary: "Western North Atlantic shelf & Stellwagen Bank (DCLDE 2013 / NOAA Right Whale monitoring).".into(),
        presets: vec![
            SpeciesPreset {
                id: "narw_upcall".into(),
                common_name: "North Atlantic Right Whale Upcall".into(),
                scientific_name: "Eubalaena glacialis".into(),
                region: "NW Atlantic".into(),
                low_freq_hz: 50.0,
                high_freq_hz: 250.0,
                recommended_sample_rate_hz: 2_000,
                recommended_nfft: 256,
                recommended_detector: "RightWhaleUpsweep + BLED".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.6, 1.8),
                notes: "Stereotyped arched contact upcall sweeping ~70 -> 200 Hz over ~1 s; primary target for ship-strike mitigation.".into(),
                citation: "Gillespie, D. (2004). Detection and classification of right whale calls using an 'edge' detector operating on a smoothed spectrogram. Canadian Acoustics, 32(2), 39-47; Parks, S. E., & Tyack, P. L. (2005). J. Acoust. Soc. Am., 117(5), 3297-3306.".into(),
            },
            SpeciesPreset {
                id: "nw_atlantic_humpback".into(),
                common_name: "NW Atlantic Humpback Whale".into(),
                scientific_name: "Megaptera novaeangliae".into(),
                region: "NW Atlantic".into(),
                low_freq_hz: 80.0,
                high_freq_hz: 4_000.0,
                recommended_sample_rate_hz: 16_000,
                recommended_nfft: 1024,
                recommended_detector: "GPL + WhistleMoan".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.4, 4.5),
                notes: "Broadband song phrases and social feeding calls across 80 Hz - 4 kHz.".into(),
                citation: "Payne, R. S., & McVay, S. (1971). Songs of humpback whales. Science, 173(3997), 585-597.".into(),
            },
            SpeciesPreset {
                id: "sperm_whale_physeter".into(),
                common_name: "Sperm Whale Regular Clicks & IPI".into(),
                scientific_name: "Physeter macrocephalus".into(),
                region: "NW Atlantic".into(),
                low_freq_hz: 2_000.0,
                high_freq_hz: 18_000.0,
                recommended_sample_rate_hz: 96_000,
                recommended_nfft: 512,
                recommended_detector: "SPICE + SpermIpi + PAMGuard ClickClassifier".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.005, 0.025),
                notes: "Multi-pulsed foraging clicks (0.4-2.0 s ICI); cepstral inter-pulse interval (2-9 ms) yields acoustic body length via Gordon/Growcott allometry.".into(),
                citation: "Gordon, J. C. D. (1991). Evaluation of a method for determining the length of sperm whales (Physeter catodon) from their vocalizations. Journal of Zoology, 224(2), 301-314; Growcott, A., Miller, B., Sirguey, P., Slooten, E., & Dawson, S. (2011). J. Acoust. Soc. Am., 130(1), 568-574.".into(),
            },
        ],
    }
}

fn terrestrial_pack() -> RegionalPresetPack {
    RegionalPresetPack {
        pack_id: "terrestrial".into(),
        name: "Terrestrial Pack".into(),
        region_summary: "Avian, amphibian, and ultrasonic chiropteran bioacoustics (AudioMoth / Song Meter / BirdNET workflows).".into(),
        presets: vec![
            SpeciesPreset {
                id: "avian_dawn_chorus".into(),
                common_name: "Avian Dawn Chorus (BirdNET)".into(),
                scientific_name: "Aves spp.".into(),
                region: "Terrestrial".into(),
                low_freq_hz: 500.0,
                high_freq_hz: 12_000.0,
                recommended_sample_rate_hz: 48_000,
                recommended_nfft: 1024,
                recommended_detector: "OnnxModel (BirdNET) + BLED".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.1, 3.0),
                notes: "3-second BirdNET sliding windows @ 48 kHz combined with ecoacoustic indices (ACI/ADI/NDSI) for biodiversity monitoring.".into(),
                citation: "Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. Ecological Informatics, 61, 101236.".into(),
            },
            SpeciesPreset {
                id: "amphibian_anuran_chorus".into(),
                common_name: "Amphibian Anuran Chorus".into(),
                scientific_name: "Anura spp.".into(),
                region: "Terrestrial".into(),
                low_freq_hz: 400.0,
                high_freq_hz: 6_000.0,
                recommended_sample_rate_hz: 32_000,
                recommended_nfft: 1024,
                recommended_detector: "BLED + VAD".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.05, 2.0),
                notes: "Nocturnal and wet-season frog/toad advertisement calls; harmonic pulse trains between 400 Hz and 6 kHz.".into(),
                citation: "Wells, K. D. (2007). The Ecology and Behavior of Amphibians. University of Chicago Press; Xie, J., Towsey, M., Zhang, J., & Roe, P. (2016). Ecological Informatics, 32, 134-144.".into(),
            },
            SpeciesPreset {
                id: "echolocation_bats".into(),
                common_name: "Echolocation Bats (Ultrasonic)".into(),
                scientific_name: "Chiroptera spp.".into(),
                region: "Terrestrial".into(),
                low_freq_hz: 20_000.0,
                high_freq_hz: 140_000.0,
                recommended_sample_rate_hz: 384_000,
                recommended_nfft: 512,
                recommended_detector: "WhistleMoan + SPICE".into(),
                recommend_shrimp_veto: false,
                call_duration_range_sec: (0.002, 0.025),
                notes: "Ultrasonic FM/CF-FM echolocation pulses (20-140 kHz); supports GUANO metadata inspection from AudioMoth/Anabat/Wildlife Acoustics.".into(),
                citation: "Mac Aodha, O., Gibb, R., Barlow, K. E., Browning, E., Firman, M., Freeman, R., Harder, B., Kinsey, L., Mead, G. R., Newson, S. E., Pandourski, I., Parsons, S., Russ, J., Szodoray-Paradi, A., Szodoray-Paradi, F., Tilova, E., Girolami, M., Brostow, G., & Jones, K. E. (2018). Bat detective—Deep learning tools for bat acoustic signal detection. PLOS Computational Biology, 14(3), e1005995.".into(),
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_packs_contain_expected_species_and_roundtrip_serde() {
        let packs = list_regional_presets();
        assert_eq!(packs.len(), 4);
        assert_eq!(packs[0].pack_id, "arabian_sea_indian_ocean");
        assert_eq!(packs[0].presets.len(), 8);

        let sousa = find_preset_by_id("sousa_plumbea").expect("Sousa plumbea preset missing");
        assert!(sousa.recommend_shrimp_veto);
        assert_eq!(sousa.low_freq_hz, 1_500.0);
        assert_eq!(sousa.high_freq_hz, 18_000.0);

        let narw = find_preset_by_id("NARW_UPCALL").expect("Case-insensitive lookup failed");
        assert_eq!(narw.scientific_name, "Eubalaena glacialis");

        let json = serde_json::to_string(&packs).unwrap();
        let decoded: Vec<RegionalPresetPack> = serde_json::from_str(&json).unwrap();
        assert_eq!(packs, decoded);

        for pack in &packs {
            for p in &pack.presets {
                assert!(!p.citation.trim().is_empty(), "Missing citation on {}", p.id);
                assert!(p.high_freq_hz > p.low_freq_hz, "Invalid band on {}", p.id);
            }
        }
    }
}

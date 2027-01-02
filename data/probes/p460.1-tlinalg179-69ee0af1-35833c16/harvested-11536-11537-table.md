# p460.1 tlinalg-rs#179 frozen rows harvest (jobs 11536, 11537)

- expected rows: 12
- raw row records: 144 from 24 files
- summary rows: 12
- every expected row has 6 before + 6 after launches

| suite | case | dtype | threads | shape | before ms | after ms | ratio | delta % | before ok | after ok | before MHz | after MHz |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/public_api | lu | f64 | 4 | 1024x1024 | 6.714924500 | 4.874602500 | 0.725936 | -27.406 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | det | f64 | 4 | 1024x1024 | 6.739598500 | 4.908471000 | 0.728303 | -27.170 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | slogdet | f64 | 4 | 1024x1024 | 6.717754000 | 4.881681500 | 0.726684 | -27.332 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | batched_triangular_solve | f64 | 4 | 1024x2x2,rhs=1 | 0.039928500 | 0.036189000 | 0.906345 | -9.365 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | batched_lu | f64 | 4 | 1024x2x2 | 0.113496500 | 0.112571000 | 0.991846 | -0.815 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | batched_qr | f64 | 4 | 1024x2x2 | 0.238922500 | 0.232783000 | 0.974303 | -2.570 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| cpu/public_api | lu | f64 | 8 | 1024x1024 | 5.617103000 | 3.788411000 | 0.674442 | -32.556 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| cpu/public_api | det | f64 | 8 | 1024x1024 | 5.654088000 | 3.857584000 | 0.682265 | -31.774 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| cpu/public_api | slogdet | f64 | 8 | 1024x1024 | 5.637343000 | 3.814051000 | 0.676569 | -32.343 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| cpu/public_api | batched_triangular_solve | f64 | 8 | 1024x2x2,rhs=1 | 0.040083500 | 0.036359000 | 0.907081 | -9.292 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| cpu/public_api | batched_lu | f64 | 8 | 1024x2x2 | 0.112102000 | 0.112846500 | 1.006641 | +0.664 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| cpu/public_api | batched_qr | f64 | 8 | 1024x2x2 | 0.238598000 | 0.238633000 | 1.000147 | +0.015 | 6/6 | 6/6 | 2992.8 | 2983.8 |

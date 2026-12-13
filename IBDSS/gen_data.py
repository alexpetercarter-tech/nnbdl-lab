"""Generate synthetic Cedarline Home Goods data (sample extract) for the IBDSS capstone."""
import numpy as np, pandas as pd, json
rng = np.random.default_rng(42)
regions = {"OH":"East Central","IN":"West Central","MI":"North","KY":"South","PA":"East","TN":"South"}
counts = {"OH":16,"IN":10,"MI":11,"KY":8,"PA":11,"TN":8}
stores=[]
for st,n in counts.items():
    for i in range(1,n+1):
        stores.append({"store_code":f"{st}-{i:03d}","state":st,"region":regions[st],
                       "format":rng.choice(["Standard","Large","Compact"],p=[.6,.25,.15]),
                       "size_sqft":int(rng.integers(18,42)*1000),
                       "open_date":str(pd.Timestamp("2008-01-01")+pd.Timedelta(days=int(rng.integers(0,4000)))).split()[0],
                       "status":"Active"})
stores=pd.DataFrame(stores); stores.to_csv("data/stores.csv",index=False)
cats={"Kitchen":(420,0.42),"Bedding":(360,0.48),"Bath":(250,0.46),"Home Decor":(300,0.52),
      "Furniture":(180,0.38),"Seasonal Decor":(160,0.55),"Storage":(220,0.44),"Outdoor Living":(150,0.40)}
weeks=pd.date_range("2023-01-02","2025-12-29",freq="W-MON")
fmt_mult={"Standard":1.0,"Large":1.35,"Compact":0.7}
rows=[]
for _,s in stores.iterrows():
    sm=fmt_mult[s.format]*rng.uniform(0.85,1.15)
    for c,(base,margin) in cats.items():
        lvl=base*sm*rng.uniform(0.8,1.2)
        for w in weeks:
            wk=w.isocalendar().week; yr=w.year
            season=1+0.10*np.sin(2*np.pi*(wk-10)/52)
            if c=="Seasonal Decor": season=0.4+ (3.2 if 44<=wk<=51 else 0.0)*np.exp(-((wk-48)/3)**2)*1+ (0.3 if 44<=wk<=52 else 0)
            if c=="Outdoor Living": season=0.5+1.0*np.exp(-((wk-22)/7)**2)
            holiday=1.0+ (0.55 if wk in (47,48) else 0.25 if 49<=wk<=51 else 0)
            trend=1+0.02*(yr-2023)
            promo=rng.random()<0.18
            disc=float(rng.choice([0.10,0.15,0.20,0.30])) if promo else 0.0
            lift=1+ (1.6*disc if promo else 0)
            mu=lvl*season*holiday*trend*lift
            demand=rng.poisson(max(mu,1))
            onhand=int(demand*rng.uniform(0.85,1.6))
            if c in ("Kitchen","Bedding") and wk>=46 and yr==2025: onhand=int(demand*rng.uniform(0.6,1.05))
            units=min(demand,onhand)
            price=float(np.round(rng.uniform(22,60)*(1.6 if c=="Furniture" else 1),2))
            rows.append((w.date(),s.store_code,s.region,c,units,demand,onhand,promo,disc,price,margin))
weekly=pd.DataFrame(rows,columns=["week_start","store_code","region","category","units_sold","true_demand","on_hand","promo_flag","discount_pct","avg_price","base_margin"])
weekly["net_sales"]=(weekly.units_sold*weekly.avg_price*(1-weekly.discount_pct)).round(2)
weekly["gross_margin"]=(weekly.net_sales-weekly.units_sold*weekly.avg_price*(1-weekly.base_margin)).round(2)
weekly["stockout_flag"]=(weekly.true_demand>weekly.on_hand)
weekly.drop(columns=["true_demand","base_margin"]).to_csv("data/weekly_store_category.csv",index=False)

# raw transaction extract with deliberate quality issues
n=60000
tx=pd.DataFrame({
 "transaction_id":[f"T-{88000000+i}" for i in range(n)],
 "txn_date":pd.to_datetime(rng.choice(pd.date_range("2025-09-01","2025-12-28"),n)).strftime("%Y-%m-%d"),
 "store_code":rng.choice(stores.store_code,n),
 "channel":rng.choice(["In-Store","Online"],n,p=[.72,.28]),
 "sku":[f"{rng.choice(['KT','BD','BT','HD','FN','DC','ST','OL'])}-{rng.integers(10000,60000)}" for _ in range(n)],
 "qty":rng.integers(1,5,n),
 "unit_price":np.round(rng.uniform(8,180,n),2),
 "discount_pct":rng.choice([0,0,0,0.1,0.15,0.2,0.3],n),
 "loyalty_id":[f"L-{rng.integers(1000000,9999999)}" if r<0.62 else None for r in rng.random(n)],
})
idx=rng.choice(n,1500,replace=False); tx.loc[idx[:500],"store_code"]=tx.loc[idx[:500],"store_code"].str.lower().str.replace("-0","",regex=False)
tx.loc[idx[500:900],"txn_date"]=pd.to_datetime(tx.loc[idx[500:900],"txn_date"]).dt.strftime("%m/%d/%Y")
tx.loc[idx[900:1100],"channel"]="online"
tx.loc[idx[1100:1250],"qty"]=-1
tx.loc[idx[1250:1300],"unit_price"]=tx.loc[idx[1250:1300],"unit_price"]*100
tx.loc[idx[1300:1400],"unit_price"]=np.nan
tx.loc[idx[1400:1500],"txn_date"]=None
tx=pd.concat([tx,tx.sample(800,random_state=1)]).sample(frac=1,random_state=2).reset_index(drop=True)
tx.to_csv("data/sales_transactions_extract.csv",index=False)

# loyalty members features (snapshot at 2025-09-30) + 90-day outcome
m=40000
recency=rng.gamma(2.0,35,m).clip(1,720).round()
freq=rng.poisson(6,m)+1
monetary=np.round(freq*rng.uniform(25,90,m),2)
tenure=rng.integers(30,3000,m)
online_share=rng.beta(2,4,m).round(2)
promo_share=rng.beta(2,3,m).round(2)
avg_rating=np.round(rng.uniform(2,5,m),1)
tier=rng.choice(["Silver","Gold","Platinum"],m,p=[.65,.27,.08])
emails=rng.choice([0,1],m,p=[.3,.7])
logit=-1.2+0.018*recency-0.22*freq-0.0004*tenure+0.9*(avg_rating<3)-0.5*emails+1.1*promo_share-0.3*(tier!="Silver")
p=1/(1+np.exp(-logit)); lapsed=(rng.random(m)<p).astype(int)
mem=pd.DataFrame({"loyalty_id":[f"L-{1000000+i}" for i in range(m)],"tier":tier,"tenure_days":tenure,
 "recency_days":recency,"frequency_12m":freq,"monetary_12m":monetary,"online_share":online_share,
 "promo_share":promo_share,"avg_survey_rating":avg_rating,"email_opt_in":emails,"lapsed_90d":lapsed})
mem.to_csv("data/loyalty_member_features.csv",index=False)

prods=[{"sku":"KT-11802","name":"Stainless Steel 6-Qt Pressure Cooker","category":"Kitchen","brand":"Hearthwell","unit_cost":52.40,"list_price":89.00,"attributes":{"capacity_qt":6,"wattage":1000},"supplier_id":"SUP-0147","seasonal":False},
       {"sku":"DC-45120","name":"Pre-Lit Garland 9 ft","category":"Seasonal Decor","unit_cost":"14.10","list_price":34.99,"attributes":{"length_ft":9,"bulb_type":"LED"},"seasonal":"Y"},
       {"sku":"BD-20931","name":"Cotton Quilt Set Queen","category":"Bedding","brand":"Lakeshore Linen","unit_cost":41.00,"list_price":79.99,"attributes":{"size":"Queen","material":"Cotton"},"supplier_id":"SUP-0212","seasonal":False}]
json.dump(prods,open("data/products_sample.json","w"),indent=2)
print(stores.shape, weekly.shape, tx.shape, mem.shape, mem.lapsed_90d.mean().round(3))

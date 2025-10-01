import streamlit as st
import pickle
import numpy as np
import pandas as pd
from streamlit_extras.metric_cards import style_metric_cards  # For better metric display (optional)
from PIL import Image, ImageDraw, ImageFont
import io
import base64

# Initialize session state for theme
if 'theme' not in st.session_state:
    st.session_state.theme = 'Dark'

# --- Sidebar ---
# Add logo to sidebar and center it
_, col2, _ = st.sidebar.columns([1, 2, 1])
with col2:
    st.image('logo.jpg', width=180)

st.sidebar.markdown("<h5 style='text-align: center;'>Let Data Decide The Prices!</h5>", unsafe_allow_html=True)

st.sidebar.markdown("""
**Predict the price of any laptop configuration!**

- Powered by Machine Learning
- Dark, Light modern UI
- Easy to use
""")

# Theme selection with session state
new_theme = st.sidebar.selectbox('Theme', ['Dark', 'Light'], index=0 if st.session_state.theme == 'Dark' else 1)
if new_theme != st.session_state.theme:
    st.session_state.theme = new_theme
    st.rerun()

theme = st.session_state.theme

# --- Dynamic CSS for theme ---
if theme == 'Dark':
    heading_color = '#f1f1f1'
    subheading_color = '#888'
    st.markdown(
        """
        <style>
        body {
            background-color: #181818;
            color: #f1f1f1;
        }
        .stApp {
            background-color: #181818;
            color: #f1f1f1;
        }
        .stSidebar, .stSidebarContent {
            background: #232526 !important;
            color: #f1f1f1 !important;
        }
        .stButton>button {
            color: #fff;
            background: linear-gradient(90deg, #232526 0%, #414345 100%);
            border: none;
            border-radius: 8px;
            padding: 0.5em 2em;
            font-weight: bold;
            font-size: 1.1em;
        }
        .stSelectbox>div>div {
            background-color: #232526;
            color: #fff;
        }
        .stSelectbox label, .stSlider label, .stToggle label, .stNumberInput label {
            color: #f1f1f1 !important;
        }
        .stNumberInput>div>input {
            background-color: #232526;
            color: #fff;
        }
        /* Dark theme: keep textbox dark */
        div[data-baseweb="input"] {
            background-color: #232526 !important;
            color: #fff !important;
            border-color: #3a3a3a !important;
        }
        div[data-baseweb="input"] input {
            color: #fff !important;
        }
        .stSlider>div {
            color: #fff;
        }
        div[data-testid="stStatusWidget-success"] .stAlert {
            background-color: #1a3e36;
            color: #a8e6cf;
            border: 1px solid #2a6b57;
        }
        div[data-testid="stStatusWidget-error"] .stAlert {
            background-color: #4d1f1f;
            color: #ffc0c0;
            border: 1px solid #8b2828;
        }
        .stAlert, .stAlert * {
            color: #a8e6cf !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
else:
    heading_color = '#222'
    subheading_color = '#444'
    st.markdown(
        """
        <style>
        body {
            background-color: #f5f6fa;
            color: #222;
        }
        .stApp {
            background-color: #f5f6fa;
            color: #222;
        }
        .stSidebar, .stSidebarContent {
            background: #e0eafc !important;
            color: #222 !important;
        }
        .stButton>button {
            color: #222;
            background: linear-gradient(90deg, #e0eafc 0%, #cfdef3 100%);
            border: none;
            border-radius: 8px;
            padding: 0.5em 2em;
            font-weight: bold;
            font-size: 1.1em;
        }
        .stSelectbox>div>div {
            background-color: #fff;
            color: #222;
        }
        .stSelectbox label, .stSlider label, .stToggle label, .stNumberInput label {
            color: #222 !important;
        }
        /* Ensure toggle labels (Touchscreen, IPS) appear black in light theme */
        .stApp div[data-testid="stWidgetLabel"] {
            color: #222 !important;
        }
        .stNumberInput>div>input {
            background-color: #fff !important;
            color: #222 !important;
        }
        /* Ensure number input container and input reflect light theme */
        div[data-baseweb="input"] {
            background-color: #fff !important;
            color: #222 !important;
            border-color: #d0d7de !important;
        }
        div[data-baseweb="input"] input {
            background-color: #fff !important;
            color: #222 !important;
        }
        .stSlider>div {
            color: #222;
        }
        div[data-testid="stStatusWidget-success"] .stAlert {
            background-color: #e6fffa;
            color: #1a7d5a;
            border: 1px solid #a8e6cf;
        }
        div[data-testid="stStatusWidget-error"] .stAlert {
            background-color: #fff0f0;
            color: #d32f2f;
            border: 1px solid #ffc0c0;
        }
        .stAlert, .stAlert * {
            color: #222 !important;
        }
        /* Make toggle (off state) clearly visible in Light theme - black track */
        div[role="switch"][aria-checked="false"] {
            outline: 0 !important;
        }
        div[role="switch"][aria-checked="false"] > div {
            background-color: #000 !important; /* black track */
            border: 1px solid #000 !important;  /* black border */
        }
        div[data-baseweb="switch"] {
            border-radius: 16px !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# --- Initialize numeric inputs state and sync callbacks ---
if 'weight' not in st.session_state:
    st.session_state.weight = 1.5
if 'screen_size' not in st.session_state:
    st.session_state.screen_size = 13.0
if 'ram' not in st.session_state:
    st.session_state.ram = 8
if 'hdd' not in st.session_state:
    st.session_state.hdd = 0
if 'ssd' not in st.session_state:
    st.session_state.ssd = 0

def sync_weight_from_slider():
    st.session_state.weight = st.session_state.weight_slider
    st.session_state.weight_number = st.session_state.weight_slider

def sync_weight_from_number():
    st.session_state.weight = st.session_state.weight_number
    st.session_state.weight_slider = st.session_state.weight_number

def sync_screen_from_slider():
    st.session_state.screen_size = st.session_state.screen_size_slider
    st.session_state.screen_size_number = st.session_state.screen_size_slider

def sync_screen_from_number():
    st.session_state.screen_size = st.session_state.screen_size_number
    st.session_state.screen_size_slider = st.session_state.screen_size_number

def sync_ram_from_slider():
    st.session_state.ram = int(st.session_state.ram_slider)
    st.session_state.ram_number = int(st.session_state.ram_slider)

def sync_ram_from_number():
    st.session_state.ram = int(st.session_state.ram_number)
    st.session_state.ram_slider = int(st.session_state.ram_number)

def sync_hdd_from_slider():
    st.session_state.hdd = int(st.session_state.hdd_slider)
    st.session_state.hdd_number = int(st.session_state.hdd_slider)

def sync_hdd_from_number():
    st.session_state.hdd = int(st.session_state.hdd_number)
    st.session_state.hdd_slider = int(st.session_state.hdd_number)

def sync_ssd_from_slider():
    st.session_state.ssd = int(st.session_state.ssd_slider)
    st.session_state.ssd_number = int(st.session_state.ssd_slider)

def sync_ssd_from_number():
    st.session_state.ssd = int(st.session_state.ssd_number)
    st.session_state.ssd_slider = int(st.session_state.ssd_number)

# --- Load model and data ---
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

# --- Laptop Image Generation Function ---
def generate_laptop_image(brand, type_name, ram, cpu, gpu, screen_size, price):
    """Generate a laptop image representation based on specifications"""
    try:
        # Create a new image with a laptop-like aspect ratio
        width, height = 300, 200
        img = Image.new('RGB', (width, height), color='#2c3e50')
        draw = ImageDraw.Draw(img)
        
        # Brand colors mapping
        brand_colors = {
            'Apple': '#007AFF',
            'HP': '#0096D6', 
            'Dell': '#007DB8',
            'Lenovo': '#E2231A',
            'Asus': '#000000',
            'Acer': '#83B81A',
            'MSI': '#FF0000',
            'Samsung': '#1428A0',
            'Microsoft': '#00BCF2',
            'Razer': '#00FF00'
        }
        
        primary_color = brand_colors.get(brand, '#3498db')
        
        # Draw laptop base (bottom part)
        laptop_base = [(50, 120), (250, 120), (260, 140), (40, 140)]
        draw.polygon(laptop_base, fill=primary_color, outline='#34495e', width=2)
        
        # Draw laptop screen (top part)
        screen_rect = [(60, 30), (240, 30), (250, 120), (50, 120)]
        draw.polygon(screen_rect, fill='#ecf0f1', outline='#34495e', width=2)
        
        # Draw screen content area
        screen_content = [(70, 40), (230, 40), (240, 110), (60, 110)]
        draw.polygon(screen_content, fill='#ffffff', outline='#bdc3c7', width=1)
        
        # Add brand text - use default font to avoid issues
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()
        
        # Brand name - simplified positioning
        draw.text((width//2 - 20, 45), brand, fill=primary_color, font=font_large)
        
        # Type name
        draw.text((width//2 - 30, 65), type_name, fill='#7f8c8d', font=font_small)
        
        # Specifications - handle CPU name safely
        cpu_brand = cpu.split()[0] if cpu and len(cpu.split()) > 0 else "CPU"
        specs = [
            f"{ram}GB RAM",
            f"{cpu_brand} CPU",
            f"{screen_size}\" Screen"
        ]
        
        y_pos = 80
        for spec in specs:
            draw.text((width//2 - 30, y_pos), spec, fill='#95a5a6', font=font_small)
            y_pos += 12
        
        # Price
        price_text = f"₹{price:,.0f}"
        draw.text((width//2 - 40, 150), price_text, fill='#27ae60', font=font_small)
        
        # Convert to base64 for Streamlit
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return f"data:image/png;base64,{img_str}"
        
    except Exception as e:
        # If image generation fails, return None so we can handle it gracefully
        print(f"Image generation failed: {e}")
        return None

def get_laptop_image_url(brand, type_name, ram, cpu, gpu, screen_size, price):
    """Get laptop image - either generated or placeholder"""
    try:
        return generate_laptop_image(brand, type_name, ram, cpu, gpu, screen_size, price)
    except Exception as e:
        print(f"Error getting laptop image: {e}")
        return None

def get_laptop_image_path(brand):
    """Get the path to the laptop image for a given brand"""
    import os
    
    # Map brand names to image file names
    brand_image_map = {
        'Apple': 'APPLE.jpg',
        'HP': 'HP.jpg',
        'Dell': 'DELL.jpg',
        'Lenovo': 'LENOVO.jpg',
        'Asus': 'ASUS.jpg',
        'Acer': 'ACER.jpg',
        'MSI': 'MSI.jpg',
        'Samsung': 'SAMSUNG.jpg',
        'Microsoft': 'MICROSOFT.jpg',  # If you add Microsoft image later
        'Razer': 'RAZER.jpg'  # If you add Razer image later
    }
    
    image_filename = brand_image_map.get(brand, 'APPLE.jpg')  # Default to Apple if brand not found
    image_path = os.path.join('LAPTOPS', image_filename)
    
    # Check if the image file exists
    if os.path.exists(image_path):
        return image_path
    else:
        # Fallback to Apple image if the specific brand image doesn't exist
        fallback_path = os.path.join('LAPTOPS', 'APPLE.jpg')
        if os.path.exists(fallback_path):
            return fallback_path
        else:
            return None

def create_laptop_card_html(brand, type_name, ram, cpu, gpu, screen_size, price):
    """Create a beautiful HTML card representation of a laptop"""
    
    # Brand colors mapping
    brand_colors = {
        'Apple': {'primary': '#007AFF', 'secondary': '#5AC8FA'},
        'HP': {'primary': '#0096D6', 'secondary': '#4A90E2'}, 
        'Dell': {'primary': '#007DB8', 'secondary': '#4A90E2'},
        'Lenovo': {'primary': '#E2231A', 'secondary': '#FF6B6B'},
        'Asus': {'primary': '#000000', 'secondary': '#333333'},
        'Acer': {'primary': '#83B81A', 'secondary': '#A8E6CF'},
        'MSI': {'primary': '#FF0000', 'secondary': '#FF6B6B'},
        'Samsung': {'primary': '#1428A0', 'secondary': '#4A90E2'},
        'Microsoft': {'primary': '#00BCF2', 'secondary': '#5AC8FA'},
        'Razer': {'primary': '#00FF00', 'secondary': '#51CF66'}
    }
    
    colors = brand_colors.get(brand, {'primary': '#3498db', 'secondary': '#74b9ff'})
    
    # Handle CPU name safely
    cpu_brand = cpu.split()[0] if cpu and len(cpu.split()) > 0 else "CPU"
    
    return f"""
    <div style="
        width: 150px; 
        height: 120px; 
        background: linear-gradient(135deg, {colors['primary']} 0%, {colors['secondary']} 100%);
        border-radius: 12px;
        padding: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        position: relative;
        overflow: hidden;
    ">
        <div style="font-size: 24px; margin-bottom: 8px;">🖥️</div>
        <div style="font-weight: bold; font-size: 14px; margin-bottom: 4px;">{brand}</div>
        <div style="font-size: 10px; opacity: 0.9; margin-bottom: 6px;">{type_name}</div>
        <div style="font-size: 9px; opacity: 0.8;">
            {ram}GB • {cpu_brand}<br>
            {screen_size}" • ₹{price:,.0f}
        </div>
        <div style="
            position: absolute;
            top: -10px;
            right: -10px;
            width: 30px;
            height: 30px;
            background: rgba(255,255,255,0.1);
            border-radius: 50%;
        "></div>
    </div>
    """

st.markdown(f"<h1 style='text-align: center; color: {heading_color};'>Pricelytics</h1>", unsafe_allow_html=True)
st.markdown(f"<h4 style='text-align: center; color: {subheading_color};'>Laptop Price Prediction Made Easy</h4>", unsafe_allow_html=True)

# --- Input fields in columns ---
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        r_col1, r_col2 = st.columns([2, 1])
        with r_col1:
            st.slider('RAM (in GB)', min_value=2, max_value=64, value=st.session_state.ram, step=1, key='ram_slider', on_change=sync_ram_from_slider, help="Select the RAM size.")
        with r_col2:
            st.number_input('RAM (type)', min_value=2, max_value=64, value=st.session_state.ram, step=1, key='ram_number', on_change=sync_ram_from_number)

        h_col1, h_col2 = st.columns([2, 1])
        with h_col1:
            st.slider('HDD (in GB)', min_value=0, max_value=2048, value=st.session_state.hdd, step=128, key='hdd_slider', on_change=sync_hdd_from_slider, help="Select the HDD capacity.")
        with h_col2:
            st.number_input('HDD (type)', min_value=0, max_value=2048, value=st.session_state.hdd, step=128, key='hdd_number', on_change=sync_hdd_from_number)

        ssd_col1, ssd_col2 = st.columns([2, 1])
        with ssd_col1:
            st.slider('SSD (in GB)', min_value=0, max_value=1024, value=st.session_state.ssd, step=8, key='ssd_slider', on_change=sync_ssd_from_slider, help="Select the SSD capacity.")
        with ssd_col2:
            st.number_input('SSD (type)', min_value=0, max_value=1024, value=st.session_state.ssd, step=8, key='ssd_number', on_change=sync_ssd_from_number)
        w_col1, w_col2 = st.columns([2, 1])
        with w_col1:
            st.slider('Weight (kg)', min_value=0.5, max_value=5.0, value=st.session_state.weight, step=0.1, key='weight_slider', on_change=sync_weight_from_slider, help="Select the weight of the laptop.")
        with w_col2:
            st.number_input('Weight (kg) (type)', min_value=0.5, max_value=5.0, value=st.session_state.weight, step=0.1, format='%.1f', key='weight_number', on_change=sync_weight_from_number)
        s_col1, s_col2 = st.columns([2, 1])
        with s_col1:
            st.slider('Screen Size (inches)', min_value=10.0, max_value=18.0, value=st.session_state.screen_size, step=0.1, key='screen_size_slider', on_change=sync_screen_from_slider, help="Select the screen size.")
        with s_col2:
            st.number_input('Screen Size (type)', min_value=10.0, max_value=18.0, value=st.session_state.screen_size, step=0.1, format='%.1f', key='screen_size_number', on_change=sync_screen_from_number)
        # Unified variables for downstream usage
        weight = st.session_state.weight
        screen_size = st.session_state.screen_size
        toggle_col1, toggle_col2 = st.columns(2)
        with toggle_col1:
            touchscreen = st.toggle('Touchscreen', value=False, help="Does the laptop have a touchscreen?")
        with toggle_col2:
            ips = st.toggle('IPS Panel', value=False, help="Does the display use IPS technology?")
    with col2:
        company = st.selectbox('Brand', df['Company'].unique(), help="Select the laptop manufacturer.")
        type = st.selectbox('Type', df['TypeName'].unique(), help="Choose the type of laptop (e.g., Ultrabook, Gaming, etc.)")
        resolution = st.selectbox('Screen Resolution', [
            '1920x1080', '1366x768', '1600x900', '3840x2160',
            '3200x1800', '2880x1800', '2560x1600', '2560x1440', '2304x1440'
        ], help="Choose the screen resolution.")
        cpu = st.selectbox('CPU Brand', df['Cpu brand'].unique(), help="Select the CPU brand.")
        gpu = st.selectbox('GPU Brand', df['Gpu brand'].unique(), help="Select the GPU brand.")
        os = st.selectbox('Operating System', df['os'].unique(), help="Choose the operating system.")

# --- Show configuration summary ---
st.markdown("---")
st.markdown(f"<h5 style='color:{heading_color};'>Your Configuration:</h5>", unsafe_allow_html=True)
summary_col1, summary_col2 = st.columns(2)
with summary_col1:
    st.write(f"**Brand:** {company}")
    st.write(f"**Type:** {type}")
    st.write(f"**RAM:** {st.session_state.ram} GB")
    st.write(f"**Weight:** {weight} kg")
    st.write(f"**Touchscreen:** {touchscreen}")
    st.write(f"**IPS Panel:** {ips}")
with summary_col2:
    st.write(f"**Screen Size:** {screen_size}''")
    st.write(f"**Resolution:** {resolution}")
    st.write(f"**CPU:** {cpu}")
    st.write(f"**HDD:** {st.session_state.hdd} GB")
    st.write(f"**SSD:** {st.session_state.ssd} GB")
    st.write(f"**GPU:** {gpu}")
    st.write(f"**OS:** {os}")

# --- Prediction logic ---
if st.button('Predict Price', use_container_width=True):
    with st.spinner('Predicting price...'):
        touchscreen_bin = 1 if touchscreen else 0
        ips_bin = 1 if ips else 0
        X_res = int(resolution.split('x')[0])
        Y_res = int(resolution.split('x')[1])
        ppi = ((X_res ** 2) + (Y_res ** 2)) ** 0.5 / screen_size
        query_df = pd.DataFrame([{
            'Company': company,
            'TypeName': type,
            'Ram': st.session_state.ram,
            'Weight': weight,
            'Touchscreen': touchscreen_bin,
            'Ips': ips_bin,
            'ppi': ppi,
            'Cpu brand': cpu,
            'HDD': st.session_state.hdd,
            'SSD': st.session_state.ssd,
            'Gpu brand': gpu,
            'os': os
        }])
        try:
            predicted_price = np.exp(pipe.predict(query_df)[0])
            st.success(f"💰 The predicted price of this configuration is ₹{predicted_price:,.0f}")
            
            # --- Product Recommendations ---
            st.markdown("---")
            st.markdown(f"<h5 style='color:{heading_color};'>💡 Similar Products & Recommendations</h5>", unsafe_allow_html=True)
            
            # Find similar products based on specs and price
            similar_products = df.copy()
            
            # Filter by similar specifications (within reasonable ranges)
            similar_products = similar_products[
                (similar_products['Ram'].isin([st.session_state.ram-2, st.session_state.ram, st.session_state.ram+2, st.session_state.ram+4, st.session_state.ram-4]) | 
                 (similar_products['Ram'] >= st.session_state.ram*0.8) & (similar_products['Ram'] <= st.session_state.ram*1.2)) &
                (similar_products['Cpu brand'] == cpu) &
                (similar_products['Gpu brand'] == gpu)
            ]
            
            # If no exact matches, broaden the search
            if len(similar_products) < 3:
                similar_products = df.copy()
                similar_products = similar_products[
                    (similar_products['Ram'].isin([st.session_state.ram-4, st.session_state.ram, st.session_state.ram+4, st.session_state.ram+8, st.session_state.ram-8]) | 
                     (similar_products['Ram'] >= st.session_state.ram*0.7) & (similar_products['Ram'] <= st.session_state.ram*1.3)) &
                    (similar_products['Cpu brand'] == cpu)
                ]
            
            # Calculate price similarity score
            similar_products['price'] = np.exp(pipe.predict(similar_products[['Company', 'TypeName', 'Ram', 'Weight', 'Touchscreen', 'Ips', 'ppi', 'Cpu brand', 'HDD', 'SSD', 'Gpu brand', 'os']]))
            similar_products['price_diff'] = abs(similar_products['price'] - predicted_price)
            
            # Sort by price similarity and get top 5
            similar_products = similar_products.sort_values('price_diff').head(5)
            
            if len(similar_products) > 0:
                st.markdown(f"<p style='color:{subheading_color};'>Here are some laptops with similar specifications:</p>", unsafe_allow_html=True)
                
                for idx, product in similar_products.iterrows():
                    with st.container():
                        # Create columns with image on the left
                        img_col, specs_col, price_col = st.columns([1, 2, 1])
                        
                        with img_col:
                            # Display actual laptop image
                            image_path = get_laptop_image_path(product['Company'])
                            
                            if image_path:
                                # Display the actual laptop image
                                st.image(image_path, width=150, caption=f"{product['Company']} {product['TypeName']}")
                            else:
                                # Fallback to HTML card if image not found
                                screen_size = 13.3  # Default fallback
                                if 'ppi' in product:
                                    if product['ppi'] > 200:
                                        screen_size = 13.3
                                    elif product['ppi'] > 150:
                                        screen_size = 15.6
                                    else:
                                        screen_size = 17.3
                                
                                laptop_card = create_laptop_card_html(
                                    product['Company'], 
                                    product['TypeName'], 
                                    product['Ram'], 
                                    product['Cpu brand'], 
                                    product['Gpu brand'], 
                                    screen_size, 
                                    product['price']
                                )
                                st.markdown(laptop_card, unsafe_allow_html=True)
                        
                        with specs_col:
                            st.markdown(f"**{product['Company']} {product['TypeName']}**")
                            st.markdown(f"RAM: {product['Ram']} GB | CPU: {product['Cpu brand']}")
                            st.markdown(f"GPU: {product['Gpu brand']} | OS: {product['os']}")
                            st.markdown(f"Screen: {product['ppi']:.0f} PPI | Weight: {product['Weight']:.2f} kg")
                            st.markdown(f"Storage: {product['HDD']}GB HDD + {product['SSD']}GB SSD")
                        
                        with price_col:
                            price_diff_percent = ((product['price'] - predicted_price) / predicted_price) * 100
                            if price_diff_percent > 0:
                                st.markdown(f"<span style='color: #ff6b6b;'>₹{product['price']:,.0f}</span>", unsafe_allow_html=True)
                                st.markdown(f"<small style='color: #ff6b6b;'>+{price_diff_percent:+.1f}%</small>", unsafe_allow_html=True)
                            else:
                                st.markdown(f"<span style='color: #51cf66;'>₹{product['price']:,.0f}</span>", unsafe_allow_html=True)
                                st.markdown(f"<small style='color: #51cf66;'>{price_diff_percent:+.1f}%</small>", unsafe_allow_html=True)
                        st.markdown("---")
            else:
                st.info("No similar products found. Try adjusting your specifications.")
                
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# --- Footer ---
st.markdown(f"""
---
<div style='text-align: center; color: #888;'>
    All Rights Reserved <b>Pricelytics</b>
</div>
""", unsafe_allow_html=True)


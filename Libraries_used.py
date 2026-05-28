import matplotlib.pyplot as plt
import pandas as pd
import os

def generate_libraries_table_image():
    # Simplified data: Just Name and Version
    data = [
        ["Streamlit", "1.32.0"],
        ["Scikit-Learn", "1.4.1"],
        ["XGBoost", "2.0.3"],
        ["SHAP", "0.45.0"],
        ["Plotly", "5.20.0"],
        ["Matplotlib", "3.8.3"],
        ["Pandas", "2.2.1"],
        ["Numpy", "1.26.4"],
        ["Joblib", "1.3.2"]
    ]

    df = pd.DataFrame(data, columns=["Library Name", "Version"])

    # Create the visualization (Simplified clinical look)
    fig, ax = plt.subplots(figsize=(6, 5)) # Smaller size for just two columns
    ax.axis('off')
    ax.axis('tight')

    header_color = '#d1ecd9' # Soft mint green
    
    table = ax.table(
        cellText=df.values, 
        colLabels=df.columns, 
        cellLoc='center', 
        loc='center',
        colColours=[header_color]*2
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.5) # Adjusted scale for simple look

    # Styling cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#1f3629')
        if row == 0:
            cell.set_text_props(weight='bold', color='#164228') # Dark green text
        else:
            cell.set_facecolor('#ffffff') # White background
            
    # Save as high-resolution PNG
    output_path = os.path.join(os.getcwd(), "libraries_usage_framework.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    print(f"Successfully generated simplified library table: {output_path}")

if __name__ == "__main__":
    generate_libraries_table_image()

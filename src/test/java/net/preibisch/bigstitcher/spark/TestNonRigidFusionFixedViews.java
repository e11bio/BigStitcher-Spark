package net.preibisch.bigstitcher.spark;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.janelia.saalfeldlab.n5.N5Reader;
import org.janelia.saalfeldlab.n5.universe.StorageFormat;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import mpicbg.spim.data.registration.ViewTransformAffine;
import mpicbg.spim.data.sequence.ViewId;
import net.imglib2.FinalInterval;
import net.imglib2.Interval;
import net.imglib2.RandomAccess;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.realtransform.AffineTransform3D;
import net.imglib2.type.numeric.real.FloatType;
import net.imglib2.util.ValuePair;
import net.preibisch.mvrecon.SimulateUtil;
import net.preibisch.mvrecon.fiji.spimdata.SpimData2;
import net.preibisch.mvrecon.fiji.spimdata.XmlIoSpimData2;
import net.preibisch.mvrecon.tests.TestBoundingBox;
import net.preibisch.mvrecon.tests.TestInterestPointDetection;
import net.preibisch.mvrecon.tests.TestRegistration;
import picocli.CommandLine;
import net.preibisch.bigstitcher.spark.util.ViewUtil;
import util.URITools;

/**
 * e11bio pp-c2jqc: non-rigid fusion with views held still, grid donors, the grids' spacing and alpha as options, a
 * named output dataset, and the reference points written out.
 */
public class TestNonRigidFusionFixedViews
{
	@TempDir
	static Path tempDir;

	static SpimData2 spimData;
	static File xmlFile;
	static List< ViewId > views;
	static Interval boundingBox;

	/** How far the second view is moved after registration, so the non-rigid fusion has a misfit to close. */
	static final double[] SHIFT = { 3, -2, 1 };

	@BeforeAll
	public static void setUp() throws Exception
	{
		System.setProperty( "spark.master", "local[*]" );

		// a simulated dataset of 3 views and 200 beads, detected and registered, so its views have corresponding points
		spimData = SimulateUtil.setUp();
		TestInterestPointDetection.testDoG( spimData, "beads" );
		TestRegistration.testRegistration( spimData, "beads", false );
		boundingBox = TestBoundingBox.testBoundingBox( spimData, false );

		views = new ArrayList<>( spimData.getSequenceDescription().getViewDescriptions().keySet() );
		Collections.sort( views );
		assertTrue( views.size() >= 3 );

		// move the second view a few pixels in world space, so its points sit away from the others' and a warp must
		// bring them back
		final AffineTransform3D shift = new AffineTransform3D();
		shift.translate( SHIFT );
		spimData.getViewRegistrations().getViewRegistration( views.get( 1 ) ).preconcatenateTransform( new ViewTransformAffine( "pp-c2jqc test shift", shift ) );
		spimData.getViewRegistrations().getViewRegistration( views.get( 1 ) ).updateModel();

		xmlFile = tempDir.resolve( "dataset.xml" ).toFile();
		new XmlIoSpimData2().save( spimData, xmlFile.toURI() );
	}

	// ---- parsing and checks

	@Test
	public void viewsAreTimepointCommaSetup()
	{
		assertEquals( new HashSet<>( Arrays.asList( new ViewId( 0, 12 ), new ViewId( 1, 3 ) ) ), SparkNonRigidFusion.parseViewIds( new String[] { "0,12", " 1 , 3 " } ) );
		assertTrue( SparkNonRigidFusion.parseViewIds( null ).isEmpty() );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.parseViewIds( new String[] { "12" } ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.parseViewIds( new String[] { "a,b" } ) );
	}

	@Test
	public void gridDonorsAreReadFromCsv() throws Exception
	{
		final Path csv = tempDir.resolve( "donors.csv" );
		Files.write( csv, Arrays.asList( "timepoint,setup,donor_timepoint,donor_setup", "# crops of underlay 4", "", "0,5,0,4", "0, 6, 0, 4" ), StandardCharsets.UTF_8 );
		final Map< ViewId, ViewId > expected = new HashMap<>();
		expected.put( new ViewId( 0, 5 ), new ViewId( 0, 4 ) );
		expected.put( new ViewId( 0, 6 ), new ViewId( 0, 4 ) );
		assertEquals( expected, SparkNonRigidFusion.readGridDonors( csv.toString() ) );

		final Path twice = tempDir.resolve( "twice.csv" );
		Files.write( twice, Arrays.asList( "0,5,0,4", "0,5,0,3" ), StandardCharsets.UTF_8 );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.readGridDonors( twice.toString() ) );

		final Path short3 = tempDir.resolve( "three.csv" );
		Files.write( short3, Arrays.asList( "0,5,0" ), StandardCharsets.UTF_8 );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.readGridDonors( short3.toString() ) );
	}

	@Test
	public void viewsTheFusionCannotHonourAreRefused()
	{
		final List< ViewId > selected = Arrays.asList( new ViewId( 0, 1 ), new ViewId( 0, 2 ), new ViewId( 0, 3 ) );
		final Map< ViewId, ViewId > none = Collections.emptyMap();
		SparkNonRigidFusion.checkNonRigidViews( selected, Collections.singleton( new ViewId( 0, 1 ) ), Collections.singletonMap( new ViewId( 0, 2 ), new ViewId( 0, 3 ) ) );

		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.checkNonRigidViews( selected, Collections.singleton( new ViewId( 0, 9 ) ), none ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.checkNonRigidViews( selected, Collections.emptySet(), Collections.singletonMap( new ViewId( 0, 9 ), new ViewId( 0, 1 ) ) ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.checkNonRigidViews( selected, Collections.emptySet(), Collections.singletonMap( new ViewId( 0, 1 ), new ViewId( 0, 9 ) ) ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.checkNonRigidViews( selected, Collections.emptySet(), Collections.singletonMap( new ViewId( 0, 1 ), new ViewId( 0, 1 ) ) ) );

		final Map< ViewId, ViewId > chain = new HashMap<>();
		chain.put( new ViewId( 0, 1 ), new ViewId( 0, 2 ) );
		chain.put( new ViewId( 0, 2 ), new ViewId( 0, 3 ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.checkNonRigidViews( selected, Collections.emptySet(), chain ) );
	}

	@Test
	public void theControlPointDistanceIsOneNumberOrThree()
	{
		assertArrayEquals( new long[] { 8, 8, 8 }, SparkNonRigidFusion.parseControlPointDistance( "8" ) );
		assertArrayEquals( new long[] { 16, 16, 4 }, SparkNonRigidFusion.parseControlPointDistance( "16,16,4" ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.parseControlPointDistance( "0" ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.parseControlPointDistance( "8,8" ) );
		assertThrows( IllegalArgumentException.class, () -> SparkNonRigidFusion.parseControlPointDistance( "x" ) );
	}

	@Test
	public void aBlockHoldsARealPositionUpToItsLastPixel()
	{
		final Interval block = new FinalInterval( new long[] { 10, 10, 10 }, new long[] { 19, 19, 19 } );
		assertTrue( SparkNonRigidFusion.contains( block, new double[] { 10, 10, 10 } ) );
		assertTrue( SparkNonRigidFusion.contains( block, new double[] { 19.99, 10, 15 } ) );
		assertFalse( SparkNonRigidFusion.contains( block, new double[] { 20, 10, 15 } ) );
		assertFalse( SparkNonRigidFusion.contains( block, new double[] { 9.99, 10, 15 } ) );
	}

	@Test
	public void aDonorIsUsedForItsPointsButNotFused() throws Exception
	{
		final SpimData2 data = new XmlIoSpimData2().load( xmlFile.toURI() );
		final Interval everything = new FinalInterval( new long[] { -100000, -100000, -100000 }, new long[] { 100000, 100000, 100000 } );
		final ViewId donor = views.get( 1 );

		final ValuePair< List< ViewId >, List< ViewId > > selected =
				SparkNonRigidFusion.selectViews( data, views, everything, Collections.singleton( donor ), 50 );
		assertFalse( selected.getA().contains( donor ), "a donor is not fused" );
		assertTrue( selected.getB().contains( donor ), "a donor is used for its points" );
		assertEquals( views.size() - 1, selected.getA().size() );
	}

	@Test
	public void theOverlapExpansionDecidesWhichViewsABlockFuses() throws Exception
	{
		final SpimData2 data = new XmlIoSpimData2().load( xmlFile.toURI() );
		final ViewId view = views.get( 0 );
		data.getViewRegistrations().getViewRegistration( view ).updateModel();
		final Interval box = ViewUtil.getTransformedBoundingBox( data, view, data.getViewRegistrations().getViewRegistration( view ).getModel() );

		// a block that starts 30 px beyond the view's affine bounding box in x
		final long[] min = box.minAsLongArray(), max = box.maxAsLongArray();
		min[ 0 ] = box.max( 0 ) + 30;
		max[ 0 ] = box.max( 0 ) + 60;
		final Interval beyond = new FinalInterval( min, max );

		assertTrue( SparkNonRigidFusion.selectViews( data, views, beyond, Collections.emptySet(), 50 ).getA().contains( view ) );
		assertFalse( SparkNonRigidFusion.selectViews( data, views, beyond, Collections.emptySet(), 10 ).getA().contains( view ) );
	}

	/** Values of a block's fusion on a lattice every 6 voxels. */
	static float[] sample( final RandomAccessibleInterval< FloatType > image )
	{
		final ArrayList< Float > values = new ArrayList<>();
		final RandomAccess< FloatType > ra = image.randomAccess();
		for ( long z = 0; z < image.dimension( 2 ); z += 6 )
			for ( long y = 0; y < image.dimension( 1 ); y += 6 )
				for ( long x = 0; x < image.dimension( 0 ); x += 6 )
				{
					ra.setPosition( new long[] { x, y, z } );
					values.add( ra.get().get() );
				}
		final float[] array = new float[ values.size() ];
		for ( int i = 0; i < array.length; ++i )
			array[ i ] = values.get( i );
		return array;
	}

	static float[] fuseBlock( final Set< ViewId > fixed, final long cpd, final double alpha ) throws Exception
	{
		final SpimData2 data = new XmlIoSpimData2().load( xmlFile.toURI() );
		final RandomAccessibleInterval< FloatType > image = SparkNonRigidFusion.fuseNonRigidBlock(
				data, views, boundingBox.minAsLongArray(), new long[] { 0, 0, 0 }, boundingBox.dimensionsAsLongArray(),
				new ArrayList<>( Arrays.asList( "beads" ) ), false, Double.NaN, true,
				fixed, Collections.emptyMap(), new long[] { cpd, cpd, cpd }, alpha, 50 );
		assertNotNull( image );
		return sample( image );
	}

	static int differing( final float[] a, final float[] b )
	{
		assertEquals( a.length, b.length );
		int n = 0;
		for ( int i = 0; i < a.length; ++i )
			if ( Math.abs( a[ i ] - b[ i ] ) > 1e-3 )
				++n;
		return n;
	}

	@Test
	public void theSettingsReachTheBlocksFusion() throws Exception
	{
		final Set< ViewId > none = Collections.emptySet();
		final float[] free = fuseBlock( none, 16, 1.0 );

		assertEquals( 0, differing( free, fuseBlock( none, 16, 1.0 ) ), "the same settings fuse the same values" );
		assertTrue( differing( free, fuseBlock( Collections.singleton( views.get( 0 ) ), 16, 1.0 ) ) > 0, "holding a view still should change the fusion" );
		assertTrue( differing( free, fuseBlock( none, 48, 1.0 ) ) > 0, "the control-point distance should reach the fusion" );
		assertTrue( differing( free, fuseBlock( none, 16, 3.0 ) ) > 0, "alpha should reach the fusion" );
	}

	// ---- the fusion itself, with local Spark

	static String[] fusionArgs( final File out, final String points, final String... more )
	{
		final ArrayList< String > args = new ArrayList<>( Arrays.asList(
				"-x", xmlFile.getAbsolutePath(),
				"-o", out.getAbsolutePath(),
				"-s", "ZARR2",
				"-d", "/nonrigid/s0",
				"-ip", "beads",
				"--blockSize", "64,64,64",
				"--controlPointDistance", "16",
				"--alpha", "1.0",
				"--referencePointsOut", points,
				"--localSparkBindAddress" ) );
		args.addAll( Arrays.asList( more ) );
		return args.toArray( new String[ 0 ] );
	}

	/** The rows of a reference-points file, each split into its columns, the header checked. */
	static List< String[] > rows( final Path points ) throws Exception
	{
		final List< String > lines = Files.readAllLines( points, StandardCharsets.UTF_8 );
		assertEquals( SparkNonRigidFusion.REFERENCE_POINTS_HEADER, lines.get( 0 ) );
		final ArrayList< String[] > rows = new ArrayList<>();
		for ( final String line : lines.subList( 1, lines.size() ) )
			rows.add( line.split( "," ) );
		return rows;
	}

	static boolean ofView( final String[] row, final ViewId view )
	{
		return Integer.parseInt( row[ 0 ] ) == view.getTimePointId() && Integer.parseInt( row[ 1 ] ) == view.getViewSetupId();
	}

	static double distance( final String[] row, final int a, final int b )
	{
		double sum = 0;
		for ( int d = 0; d < 3; ++d )
		{
			final double diff = Double.parseDouble( row[ a + d ] ) - Double.parseDouble( row[ b + d ] );
			sum += diff * diff;
		}
		return Math.sqrt( sum );
	}

	static final int LOCAL = 4, AFFINE = 7, TARGET = 10, WARPED = 13;

	@Test
	public void aViewHeldStillIsNotWarpedAndTheOthersMeetItsPoints() throws Exception
	{
		final File out = tempDir.resolve( "held.zarr" ).toFile();
		final Path points = tempDir.resolve( "held_points.csv" );
		final ViewId held = views.get( 0 );

		final int exit = new CommandLine( new SparkNonRigidFusion() ).execute(
				fusionArgs( out, points.toString(), "-fv", held.getTimePointId() + "," + held.getViewSetupId() ) );
		assertEquals( 0, exit, "the non-rigid fusion with a view held still should succeed" );

		// the output is where -d names it
		try ( N5Reader reader = URITools.instantiateN5Reader( StorageFormat.ZARR2, out.toURI() ) )
		{
			assertTrue( reader.exists( "/nonrigid/s0" ), "the output dataset should be where -d names it" );
		}

		final List< String[] > rows = rows( points );
		final Set< String > heldPlaces = new HashSet<>();
		int heldRows = 0, movingRows = 0, movingOntoHeld = 0;
		final ArrayList< Double > misses = new ArrayList<>();

		for ( final String[] row : rows )
		{
			if ( ofView( row, held ) )
			{
				++heldRows;
				assertEquals( "1", row[ 2 ] );
				assertEquals( "affine", row[ 3 ] );
				assertEquals( 0.0, distance( row, WARPED, AFFINE ), 0.0, "a view held still is where its affine model puts it" );
				assertEquals( 0.0, distance( row, TARGET, AFFINE ), 1e-3, "a view held still is every target of its points" );
				heldPlaces.add( row[ AFFINE ] + "," + row[ AFFINE + 1 ] + "," + row[ AFFINE + 2 ] );
			}
		}

		for ( final String[] row : rows )
		{
			if ( ofView( row, held ) )
				continue;
			++movingRows;
			assertEquals( "0", row[ 2 ] );
			if ( heldPlaces.contains( row[ TARGET ] + "," + row[ TARGET + 1 ] + "," + row[ TARGET + 2 ] ) )
				++movingOntoHeld;
			if ( "own_grid".equals( row[ 3 ] ) )
				misses.add( distance( row, WARPED, TARGET ) );
		}

		assertTrue( heldRows > 20, "too few points of the view held still: " + heldRows );
		assertTrue( movingRows > 20, "too few points of the other views: " + movingRows );
		assertTrue( movingOntoHeld > 10, "the other views' points should be warped onto the held view's: " + movingOntoHeld );
		assertTrue( misses.size() > 20 );
		Collections.sort( misses );
		final double median = misses.get( misses.size() / 2 );
		assertTrue( median < 0.5, "a warped point should land on its target: median miss " + median + " px" );

		// and the shifted view's points needed the warp: before it they sat about |SHIFT| from their targets
		final ArrayList< Double > before = new ArrayList<>();
		for ( final String[] row : rows )
			if ( ofView( row, views.get( 1 ) ) )
				before.add( distance( row, AFFINE, TARGET ) );
		assertTrue( before.size() > 20 );
		Collections.sort( before );
		assertTrue( before.get( before.size() / 2 ) > 1.5, "the shifted view's points should start away from their targets: " + before.get( before.size() / 2 ) );
	}

	@Test
	public void withoutAViewHeldStillThatViewMovesToo() throws Exception
	{
		final File out = tempDir.resolve( "free.zarr" ).toFile();
		final Path points = tempDir.resolve( "free_points.csv" );
		final ViewId first = views.get( 0 );

		assertEquals( 0, new CommandLine( new SparkNonRigidFusion() ).execute( fusionArgs( out, points.toString() ) ) );

		int firstRows = 0, moved = 0;
		for ( final String[] row : rows( points ) )
			if ( ofView( row, first ) )
			{
				++firstRows;
				assertNotEquals( "affine", row[ 3 ] );
				if ( distance( row, TARGET, AFFINE ) > 1e-3 )
					++moved;
			}
		assertTrue( firstRows > 20 );
		assertTrue( moved > 10, "with nothing held still, the first view's points go to averages: " + moved );
	}

	@Test
	public void aViewHeldStillThatIsNotSelectedFailsTheRun() throws Exception
	{
		final File out = tempDir.resolve( "refused.zarr" ).toFile();
		final Path points = tempDir.resolve( "refused_points.csv" );
		assertNotEquals( 0, new CommandLine( new SparkNonRigidFusion() ).execute( fusionArgs( out, points.toString(), "-fv", "0,9999" ) ) );
		assertFalse( Files.exists( points ) );
	}
}
